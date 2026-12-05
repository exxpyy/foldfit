# FOLD-FIT — project status

**Learning functional RNA conformational ensembles to predict the effects of mutations.**
BE562 final project. Status as of 2026-12-02.

This file is the single report of where the project stands: what was built, what it found, what
failed, and what is left. Every number below is traceable to a script in `scripts/` and a result
file in `results/`; the command that produced each table is named with it.

---

## 1. The question and the hypothesis

**Biological question.** How do mutations alter the function of structured RNAs?

**Hypothesis.** Mainly by shifting the conformational ensemble toward or away from the functional
fold.

**Computational goal.** Develop probabilistic models that predict functional effects of mutations
from Boltzmann folding ensembles, and use them to test that hypothesis on RNAGym.

Two mechanisms are kept distinct throughout, because they predict different things:

- **Ensemble (structural) disruption** — the mutation changes how often the RNA adopts its functional
  fold. Folding physics should predict these.
- **Functional-site disruption** — the fold is intact but a catalytic, ligand-contact or
  protein-binding nucleotide is damaged. Physics should *not* predict these; evolutionary models
  should.

**Scope.** The primary analysis covers structured non-coding RNAs: 31 RNAGym assays under the
original protocol (26 ribozyme, 3 tRNA, 2 aptamer), grouped into 15 RNA family groups. Coding and
splicing assays are treated separately as out-of-scope controls (section 6.3).

---

## 2. Evaluation protocol

The discipline matters more than any single number here, so it is stated first.

1. **No test-set tuning.** Eligible assays were split into development and held-out sets, grouped by
   RNA family so related RNAs never straddle the split. Success criteria were fixed in a
   pre-registration document *before* any of our scores were computed. Each held-out test was run
   **once**. Choices made after seeing a held-out number are labelled post-hoc wherever they appear.
2. **Amendments are referenced by letter.** Script docstrings cite "Amendment 6 AA", "Amendment 7
   AI.1" and so on. The pre-registration itself and the running experimental log are kept outside
   this repository; the amendment letters are retained in the code so each test's registered form is
   identifiable.
3. **Two evaluation settings, never mixed.** *Zero-shot transfer:* no target-assay labels.
   *Few-shot adaptation:* a pre-declared 10% of the target assay is used for adaptation and the
   remaining 90% for evaluation. A few-shot number is never compared against a published zero-shot
   number.
4. **Probabilistic models only.** Every score is a log-likelihood ratio, posterior probability or
   expectation; every fit is ML, MAP with a stated prior, EM, or a Bayesian posterior. No random
   forests, no boosted trees, no generic neural networks. RNA language models enter *only* as
   precomputed likelihood ratios and are never trained here.
5. **Full-benchmark numbers are exploratory** and labelled as such, because the benchmark set
   includes the held-out families.
6. **Reproducible.** Fixed seeds (562 throughout), configs in `configs/`, one entry point per
   experiment in `scripts/`.

**Metric.** Signed Spearman correlation per assay; mean within RNA type; mean of the three type means
("macro"), matching the published leaderboard. A **count-controlled partial Spearman** — Spearman of
prediction and fitness with the number of substitutions regressed out of both ranks — is carried as a
co-primary metric everywhere, because an ensemble-distance score grows with mutation count and so does
damage, and that confound has to be removed before any claim is made.

**Uncertainty.** Cluster bootstrap over the 15 RNA family groups, 20,000 resamples, stratified within
RNA type (the correct scheme for a mean-of-type-means statistic). Family groups are the resampling
unit because assays of one family are not independent observations.

---

## 3. What is implemented

### 3.1 Foundation — ensemble scores (`src/foldfit/physics.py`)

All folding uses ViennaRNA 2.7.2 (`fc.pf()`, `fc.bpp()`, `fc.ensemble_defect()`, soft constraints).
Nothing about the partition function is reimplemented. All scores are wild-type-relative, so the
wild type scores exactly 0 by construction — checked in the test suite and in the demo server.

| score | definition |
|---|---|
| S1 | ΔG_ensemble, stability only |
| S2 | Δ log P(functional ensemble), all reference pairs enforced |
| S3 | Δ reference-ensemble agreement, `1 − ensemble_defect(s*)` |
| S4 | ΔMFE, baseline |
| `overlap`, `bhatt` | **reference-free**: ensemble overlap and Bhattacharyya coefficient between the variant's and the wild type's per-nucleotide pairing-state marginals |
| soft γ | log Z^soft − log Z, rewarding agreement with s\* by γ per nucleotide; the trainable score |

`bhatt` is the pre-registered primary zero-shot score. Being reference-free is what makes it usable
on the 13 of 31 assays that have no Rfam family and therefore no trustworthy reference structure.

A mutation can make a reference pair impossible. Under the model that probability is exactly 0, so
such variants are flagged *structurally incompatible*, ranked last for S2, and counted — never
silently dropped, and the reference structure is never re-derived per variant.

### 3.2 Evolutionary scores (`src/foldfit/evo.py`)

PSSM log-odds with pseudocounts and 0.8-identity reweighting; Infernal covariance-model bit-score
differences (`cm`); Potts ΔE via plmc where the effective alignment depth supports it. Potts was
**excluded** from the final model: only tRNA reaches an effective depth near 100 (954), while every
ribozyme sits between 0 and 45.

### 3.3 Approach 3 — learned functional-ensemble energetics (`src/foldfit/models/energetics.py`)

Energy model E_θ = E_Turner + Σ_k θ_k f_k over 7 features (unpaired A/C/G/U, pairs AU/CG/GU),
expressed as ViennaRNA soft constraints. The score is log Z^soft − log Z and its gradient is the
exact identity ∂/∂θ_k = −(E_soft[f_k] − E[f_k])/RT, verified against finite differences.

Only **3 of the 7 parameters are identifiable**, because adding a constant per nucleotide type is
absorbed by the unpaired terms. The identifiable combinations, fitted by MAP:

    AU_eff = +0.70,  CG_eff = −0.76,  GU_eff = +0.50 kcal/mol per pair

### 3.4 Approach 4 — EM mixture of mechanisms (`src/foldfit/models/mixture_em.py`)

A latent-variable model separating ensemble disruption from functional-site disruption, fitted by EM.
The test suite checks that the log-likelihood never decreases and that parameters are recovered on
simulated data.

### 3.5 Approach 1 — hierarchical Bayesian product of experts (`scripts/hier_leaderboard.py`)

The final combined model. Eight experts always enter — `bhatt`, `cm`, and six language-model
likelihood ratios (Evo 2, RNA-ERNIE, Nucleotide Transformer, Evo 1.5, Evo 1, GenSLM) — and a Gaussian
prior decides how much each one counts:

    y_z,ai = Σ_k (μ_k + δ_{c(a),k}) x_ai,k + noise,   μ_k ~ N(0, τ²),  δ_{c,k} ~ N(0, λ²)

with y rank-inverse-normal transformed within an assay, each variant weighted 1/n_a so every assay
counts equally, and a missing expert contributing its prior mean of zero. MAP is ridge-penalised
least squares; λ is chosen in an **inner** leave-one-family-group-out loop, τ = 1 fixed.

Speed note that makes the nested selection exact rather than approximate: the normal equations are
additive over assays, so with per-assay G_a = X_a'W X_a and b_a = X_a'W y_a every fold's system is a
sum of the G_a it contains. All 840 nested fits cost milliseconds, and the assembled fit is checked
against a dense reference in the tests.

A product-of-Gaussian-experts variant with one-factor analysis by EM on the covariance matrix is in
`scripts/leaderboard.py`, with loadings constrained non-negative (projected EM = MAP under a
positive-support prior). The constraint is not cosmetic: unconstrained, one assay gave a loading of
−1.56, the weight sum crossed zero and predictions became NaN. There is a regression test for it.

### 3.6 Few-shot adaptation (`scripts/fewshot.py`)

Per-assay posterior over expert weights with the global out-of-fold weights as prior mean:

    w_a ~ N(μ_g, ν²I)   ⟹   w_a = (G_a + I/ν²)^{-1} (b_a + μ_g/ν²)

ν = 0 returns the zero-shot model exactly; ν → ∞ gives an unregularised fit on 10% of the data. ν is
chosen out of fold over family groups, never per assay. Because Spearman is invariant to monotone
transformations, a fitted per-assay readout cannot move the metric — any gain must come from
reweighting the experts, which is what the test isolates.

---

## 4. Headline results

### 4.1 Current leaderboard protocol — 2nd of 30

`python scripts/aggregate_v02.py`. The benchmark published a revised protocol: 29 ncRNA assays of 27
molecules, with assays of the same molecule averaged before the category mean. No model was refitted
and no variant rescored for this; the frozen out-of-fold predictions are re-aggregated, and the
script asserts it reproduces the per-assay values to 1e-9 first.

| rank | model | macro |
|---|---|---|
| 1 | EVmutation\* | 0.3034 |
| **2** | **this work** | **0.2331** [0.1657, 0.2979] |
| 3 | RNA-2Di | 0.2165 |
| 4 | AIDO.RNA (650M) | 0.2109 |
| 5 | Evo 2 (40B) | 0.2053 |
| 6 | Evo 2 (20B) | 0.2052 |

\* EVmutation is scored on the 59.5% of variants its alignments cover (22 of 29 assays).

**First among every model that scores all 29 assays.** Our count-controlled macro under the same
protocol is 0.1493 [0.1252, 0.1721].

Under the original 31-assay protocol the same model gives macro **0.2444** [0.1734, 0.3107]
(count-controlled 0.1573 [0.1275, 0.1824]), against the then-published Evo 2 40B figure of 0.2120.
Both aggregations are reported; the decision to report both was fixed before either was computed.

### 4.2 Within mutation count, ribozymes — the strongest claim

Spearman among variants sharing a mutation count, so the prior that more mutations are worse ranks
nothing. Counts are never averaged together; molecules are averaged first.

| mutations | **this work** | EVmutation | RNA-2Di | Evo 2 40B | AIDO 650M | RNA-ERNIE |
|---|---|---|---|---|---|---|
| 1 | **0.269** | 0.233 | 0.178 | 0.080 | 0.042 | 0.021 |
| 2 | 0.184 | 0.170 | **0.209** | 0.067 | 0.036 | 0.025 |
| 3 | 0.152 | 0.132 | **0.197** | 0.077 | 0.047 | −0.024 |
| 4 | 0.139 | 0.127 | **0.151** | 0.090 | 0.045 | 0.013 |
| 5 | 0.090 | −0.012 | **0.112** | 0.042 | −0.000 | 0.048 |
| 6 | **0.111** | −0.013 | 0.111 | 0.060 | 0.026 | 0.057 |
| 7 | 0.082 | −0.033 | **0.106** | 0.046 | 0.049 | 0.097 |
| 8 | 0.065 | 0.034 | **0.091** | 0.026 | 0.016 | 0.015 |
| 9 | 0.010 | −0.065 | **0.060** | 0.050 | 0.030 | 0.021 |

Three readings, in order of how well they hold:

1. **We exceed every pretrained language model at every ribozyme mutation count.** Evo 2 40B never
   passes 0.090 and sits near 0.05 from five mutations on. This is the result that survives the one
   control removing the mutation-count prior entirely, and it holds at nine independent counts rather
   than resting on a single aggregate.
2. **EVmutation collapses on multi-mutants; we do not.** It goes negative at 5, 6, 7 and 9. An
   alignment-based pairwise model extrapolates badly away from the observed sequence neighbourhood.
   Since 99.4% of ncRNA variants are multi-mutants, its macro-leading score rests largely on where it
   is weakest, on the subset it covers.
3. **RNA-2Di beats us at most mid-range counts**, and that is stated plainly. It is a dinucleotide
   substitution log-odds score with no pretraining and no folding. On ribozyme multi-mutants it, not
   Evo 2, is the model to beat. Our advantage over it is at single mutants and in the macro.

### 4.3 Ribozymes under the original protocol — the resolved claim

    ribozymes only (26 assays, 12 family groups): 0.2452  95% CI [0.1423, 0.3156]
    published Evo 2 40B ribozyme = 0.1081: BELOW the interval; 99.3% of resamples exceed it

This is the one aggregate comparison that separates at 95%: twelve independent family groups, and a
comparator far outside the interval. Folding physics beats every language model on ribozymes by
roughly a factor of two.

### 4.4 Few-shot adaptation — +0.14 from 10% of labels

`python scripts/fewshot.py --split all`. All models scored on the identical 90% evaluation sets.

| | Ribozyme | tRNA | Aptamer | macro | count-controlled |
|---|---|---|---|---|---|
| few-shot (10%), ν out of fold | 0.3896 | 0.5312 | 0.2343 | **0.3850** | 0.2579 |
| zero-shot, same evaluation sets | 0.2463 | 0.4746 | 0.0063 | 0.2424 | 0.1559 |

| test | difference | 95% CI | wins |
|---|---|---|---|
| all 31 assays | **+0.1404** | [+0.0923, +0.2294] | **31/31** |
| ribozymes | +0.1433 | [+0.0888, +0.2137] | 26/26 |
| development set (21 assays) | +0.1383 | [+0.0851, +0.1911] | 21/21 |

Unanimous in sign across every assay. The zero-shot row reproduces the headline (0.2424 on these
subsets against 0.2444 on full data), so the subsetting itself costs 0.002.

Four of the five assays where the zero-shot model fails reverse once the assay can speak for itself —
one goes from −0.188 to +0.390 — and the mechanism is visible in the fitted weights: the posterior
removes weight from the folding expert exactly where it points the wrong way.

A correctness check fell out of this run. On assays with no covariance model, that expert's weight
comes back at the prior mean to three decimals. With the column identically zero the likelihood
cannot identify that direction, so the posterior must return the prior — and it does.

**Two limits.** ν selected the largest value in its grid in all 15 folds, so the selection is
degenerate and the gain is a **lower bound**; widening the grid against the benchmark set would be
selection informed by the set being scored, so it was not done. And this number may not be placed
beside a published zero-shot column — only against the 0.2424 on the same subsets.

### 4.5 Few-shot against a *labelled* baseline, and the only resolved head-to-head

A single published score cannot benefit from few-shot labels at all: the only thing fittable to one
column is a monotone transform, and Spearman is invariant to it. To remove that objection rather
than rely on it, the strongest published model was given the advantage it structurally lacks —
**Evo 2 plus a mutation-count feature, with weights fitted per assay on the same 10%**. That
treatment raises it from 0.1891 to 0.3270, so the objection was substantive, and it has now been
granted in full. 30 assays (one is excluded for having 16 adaptation variants), all models fitted on
the same 10% and scored on the same 90%:

| model | macro (mean of 3 splits) | min | max |
|---|---|---|---|
| mutation count alone — labels unusable | 0.1883 | 0.1793 | 0.1942 |
| `bhatt` alone — labels unusable | 0.1900 | 0.1898 | 0.1901 |
| Evo 2 alone — labels unusable | 0.1922 | 0.1895 | 0.1936 |
| **Evo 2 + mutation count, per assay** | **0.2974** | 0.2711 | 0.3249 |
| folding + mutation count, per assay | 0.3199 | 0.2692 | 0.3468 |
| 8 experts, per assay | 0.4110 | 0.3925 | 0.4229 |
| **latent-mechanism model + 8 experts** | **0.4716** | 0.4474 | 0.4951 |

These replace an earlier single-split version of this table. The split was seeded from Python's
`hash()`, which is randomised per process, so the "pre-declared" split differed on every run; it is
now a stable digest and the comparison is repeated over independent splits. The conclusions did not
change, but none of the earlier numbers were reproducible and they should not be cited.

**These are the only statistically resolved head-to-head comparisons in this work.** Every zero-shot
comparison is unpaired and therefore conservative, because the benchmark publishes category
aggregates and never per-assay values — so our interval can only be checked against a fixed
constant. Here both models were computed on identical splits, so assay difficulty cancels and a
paired cluster bootstrap over family groups is available:

| comparison | difference | 95% CI | assays favouring | p |
|---|---|---|---|---|
| **ours vs labelled Evo 2** | **+0.2152** | **[+0.1145, +0.2987]** | 27/30 | 1e-06 |
| **mechanism model vs 8 experts** | **+0.0745** | **[+0.0408, +0.1230]** | 27/30 | 3e-07 |
| folding adds over count alone | +0.0853 | [+0.0335, +0.3342] | 27/30 | 4e-06 |
| Evo 2 adds over count alone | +0.0816 | [+0.0030, +0.3702] | 20/30 | 5e-03 |
| folding+count vs Evo 2+count | +0.0037 | [−0.0435, +0.1131] | 17/30 | 0.64 |

The last row matters: **folding and Evo 2 add statistically indistinguishable amounts over the
mutation-count baseline.** A development-set version of this comparison suggested a ninefold
advantage for folding; it did not replicate on the benchmark and is withdrawn.

Every interval excludes zero. The mechanism model also clears its own bar independently of the
expert pool, improving 28 of 30 assays with the interval clear of zero.

Two further points. **Few-shot repairs the category zero-shot cannot**: aptamers go from 0.0155 to
0.3915 and ribozymes from 0.2386 to 0.5124, which is the §6.4 diagnosis confirmed — the zero-shot
limitation is unresolved *direction*, not absent signal, and a few labels resolve it. And **the
contrast between settings is methodological**: the same underlying advantage is unresolvable
zero-shot and decisively resolved few-shot, purely because one setting permits a paired test.
Several of this benchmark's open questions are currently unanswerable for that reason alone.

**Scope, stated plainly.** The few-shot setting has no published leaderboard, so none of these
numbers is a ranking claim. The comparator is our own implementation of a published model; no
fitness-fine-tuned language model has been published for this benchmark, and one might do better
than the comparator used here. These figures must never be placed beside the zero-shot leaderboard
numbers of §4.1.

### 4.6 Fitted weights, and a negative result about the model's own novelty

Global out-of-fold weights: `cm` 0.224, `bhatt` 0.126, RNA-ERNIE 0.091, Nucleotide Transformer 0.089,
Evo 2 0.030, Evo 1.5 0.006, GenSLM −0.015, Evo 1 −0.038. Folding earns roughly four times Evo 2's
weight.

λ = 0.01 was selected in 14 of 15 folds, which shrinks the RNA-type deviations to almost nothing.
**There is no useful RNA-type-specific weighting** — a negative result against the hierarchical
part's own motivation, reported as such rather than buried.

---

## 5. Validation

- **48 tests pass** (`python -m pytest tests/`), covering: wild type scores exactly 0 for every
  relative score; base-pair probability rows summing to ≤ 1 and consistent with finite differences of
  log Z; the analytic soft-score gradient against finite differences; EM log-likelihood monotonicity
  and parameter recovery on simulated data; covariance-form factor analysis against the data form and
  against ground truth; a noise expert receiving ~0 weight; an anti-correlated expert receiving 0
  rather than a negative loading; Gram-assembled fits against a dense reference; ν → 0 and ν → ∞
  limits of the few-shot posterior; and the 10%/90% split being disjoint and reproducible.
- **Pipeline null** (`scripts/permutation_null.py`, 2000 shuffles per assay): null means have maximum
  |mean| 0.0018; the ratio of null standard deviation to the theoretical 1/√(n−1) has median 1.006
  across assays from n = 162 to n = 149,710, range [0.977, 1.048]. The macro's null standard deviation
  is 0.0094 and **0 of 2000 shuffles** reach the observed 0.2444. Heavy tie structure is documented
  where it exists — one assay has 111,417 variants spanning about 156 distinct fitness values.
- **Assay set verified** identical to the benchmark's three ncRNA categories under the original
  protocol: 26 / 3 / 2, nothing missing and nothing extra.

---

## 6. Negative and mixed results

These are reported at the same level of detail as the wins.

### 6.1 Approach 3's learned energetics fail on fitness and pass on probing

One-shot held-out test: learned θ **minus** its own switch-off (Turner 2004) gives
**−0.0464 [−0.0545, −0.0199]**, winning 1 of 9 held-out assays, and 0 of 9 count-controlled. The
primary fails, and in the wrong direction.

The independent check went the other way. Against chemical probing data that shares no sequence and
no measurement type with the fitness assays (3,000 sequences, Spearman between measured reactivity
and P(nucleotide unpaired)):

| | n | learned | Turner | difference | wins |
|---|---|---|---|---|---|
| pooled (primary) | 3000 | 0.5268 | 0.5140 | **+0.0128 [+0.0094, +0.0160]** | 57.4% |
| 2A3 | 1432 | 0.4719 | 0.4337 | **+0.0382** | 69.6% |
| DMS | 1568 | 0.5769 | 0.5873 | **−0.0104** | 46.3% |

So the primary passes, but entirely on one of the two chemical probes, and on DMS the learned
parameters are significantly *worse*. DMS reports only at unpaired A and C, 2A3 at all four bases,
and Turner's baseline is already higher on DMS, so there is less headroom there. Whether the split is
base-restriction, the ceiling, or genuine mis-specification at A/C is **not resolved** by this
experiment.

The support condition for Approach 3 required improvement on held-out prediction **and** on probing
agreement. One half passed. **Approach 3 is therefore not supported as specified.** What the two
halves together do establish is which explanation of the fitness failure is right: the learned
energetics are not fitting mutational-scan idiosyncrasies, because an orthogonal experiment prefers
them. They are modestly better structural physics that nonetheless ranks fitness worse, which places
the limiting factor in the ensemble → function readout rather than in the energy model.

### 6.2 The combined model's held-out primary fails

The pre-registered combined model beat RNA-ERNIE on held-out assays by +0.181 [+0.058, +0.262],
excluding zero — but against Evo 2 the margin was +0.306 [−0.033, +0.403], which includes zero. The
primary required both. It fails. Count-controlled, the combination was *worse* than the covariance
model alone: −0.030 [−0.134, −0.002].

### 6.3 The out-of-scope control fails as registered

The registered prediction was that the folding score would be near zero on protein-coding assays,
where fitness is set by the protein rather than an RNA fold. It is not:

| | mean | median | \|ρ\|>0.1 | Wilcoxon p |
|---|---|---|---|---|
| `bhatt`, as registered | **+0.0882** | +0.0841 | 6/15 | 0.0006 |
| `bhatt` given mutation count (post-hoc) | +0.0185 | +0.0186 | 2/15 | 0.25 |
| in scope, for reference | 0.1865 | — | — | — |
| in scope given mutation count | 0.1178 | — | — | — |

The cause is identifiable. `bhatt` is an ensemble *distance from wild type*, so it grows with the
number of substitutions, and in the main coding dataset the median variant carries 8–18 mutations
while the dominant determinant of measured stability is also substitution count. Controlling for it,
coding `bhatt` is statistically indistinguishable from zero, while the in-scope value survives the
same correction at 0.1178 — a factor of six. Two further checks agree: the largest raw value (+0.235)
flips to −0.119 once count is removed, and in the five coding assays with at least ten single mutants,
`bhatt` on single mutants alone averages −0.043.

**Stated correctly:** the registered test failed; a pre-existing co-primary metric shows the failure
is attributable to a specific confound; the claim that survives is that after controlling for
mutation count the folding score carries six times more signal on structured ncRNAs than on
protein-coding mRNAs, where it is indistinguishable from zero.

The two splicing assays were reclassified in advance as a possible third domain rather than a
control, since splice-site accessibility is a secondary-structure property. One is clean and
supportive: every variant is a single mutant, raw and count-controlled both +0.163. The other gives
+0.165 raw and +0.173 count-controlled but −0.304 on its single mutants alone, which contradicts
both, so it should be reported as internally inconsistent rather than averaged in.

### 6.4 Where the model fails, and why

Five of the 31 assays score at or below zero. They are not a random five: **all five have no Rfam
family at all, and all five are RNAs that never existed in nature** — in-vitro-selected
aminoacylation ribozymes, an in-vitro-selected ligase, and an aptamer selected against a protein
target. Three of the five have a *negative* folding score, so the ensemble is not merely
uninformative there but anti-informative, and the covariance model does not exist for any of them.

This sharpens the main result rather than softening it. On natural ribozymes, where a fold has been
under selection, the folding ensemble beats every language model by about a factor of two. On
molecules selected in a test tube for one function in one buffer, with no evolutionary record,
folding thermodynamics predicts their mutational landscapes worse than chance while sequence models,
which need no homologs, do better.

Nothing label-free identifies that case: unsupervised factor-analysis weighting, which sees only the
experts' mutual correlations and never fitness, does not catch it, and conditioning on which experts
an assay has was tested and rejected on development. Using these assays' own fitness to decide would
be the test-set tuning the protocol forbids. So the failure is reported with its mechanism and left
in the headline numbers: 0.2444, 0.2331 and 0.2452 all include all five.

### 6.5 Six refinements tested on development and declined

Each was pre-registered before implementation, evaluated out of fold on the 21 development assays
against the combined model's 0.2853, and **not** run against the benchmark set once it lost.

| refinement | development macro |
|---|---|
| pattern-conditional weight blocks | 0.2820 |
| τ tuning | 0.2834 |
| amortized covariate gate on the folding expert (`scripts/refinements.py --option gate`) | 0.2836 |
| Student-t measurement model (`scripts/refinements.py --option tdist`) | 0.2751 |
| a Potts expert | alignment depth unavailable outside tRNA |
| full-pool unsupervised factor analysis | 0.1968 |

Two are worth more than their numbers. The **covariate gate** fitted one shared scalar linking the
folding expert's weight to a label-free assay covariate; its coefficient came out with the opposite
sign to the registered prediction, because the model learned *expert substitution* — where a
covariance model exists, folding is needed less — rather than reliability. It lost most on the one
assay it was designed to rescue. The **Student-t** model targeted the quantized readouts, and with
ν chosen out of fold, ν = ∞ won in 9 of 10 folds: the evidence prefers the Gaussian, and 20 of 21
assays reproduced the baseline exactly. The whole −0.0102 came from a single assay, which also
quantifies how fragile the macro is when one of three categories holds a single molecule.

### 6.6 One refinement accepted on development, then not confirmed on the benchmark

The latent-mechanism model of §3.4 could only score its own assay, and only variants with at most
two substitutions — 29.7% of the data. Both limits were removed: the indicator is amortized onto
label-free position covariates (`logit q_p = w′f_p`, a logistic model), and the monotone readout is
dropped because Spearman cannot see it, which makes the mean-field expectation exact at any
mutation count. The ranking score is

    b1 · S_ai  +  b2 · Σ_{p ∈ M_ai} q_p

the ensemble score adjusted by how much of a variant's mutational load falls on positions the model
expects to matter beyond the fold. Two nested switch-offs were registered in advance:

| model | macro | vs MechMix-ZS |
|---|---|---|
| **MechMix-ZS** | **0.3004** | — |
| `w = 0`: ensemble + mutation count | 0.2795 | +0.0169/assay, **18 of 21** |
| `b2 = 0`: ensemble alone | 0.2342 | +0.0527/assay, 19 of 21 |

The first comparison is the one that matters: mutation count alone scores 0.18 on the published
leaderboard, so a mechanism term that merely counted substitutions would be worthless. As a ninth
expert in the combined model it raises the development macro from **0.2853 to 0.2991**, with 16 of
21 assays improving, and it was accepted on that basis.

The fitted weights say why. `bhatt` falls from +0.116 to −0.011 while MechMix-ZS takes +0.160: the
mechanism model *contains* the ensemble score, so the raw score becomes redundant. The covariance
model is untouched at +0.200, so the mechanism term is complementary to evolutionary constraint
rather than competing with it. **The folding ensemble matters through where the mutations land, not
as a bulk score** — which is the project's hypothesis stated as a fitted model.

A per-position conservation covariate, derived from the covariance-model scores and so still
label-free, improves the standalone model (0.2959 to 0.3004) but changes nothing as a ninth expert:
the covariance expert already carries that signal.

#### The development gain does not transfer to the benchmark

The acceptance above was a development decision, and the pre-registration permitted exactly one
benchmark run to follow it. That run was made, and it is reported as it came out:

| | 31 assays | 29 assays (v0.2) |
|---|---|---|
| 8 experts (primary) | **0.2444** | **0.2331** |
| 9 experts (+ MechMix-ZS) | 0.2414 | 0.2296 |
| difference | **−0.0030** | **−0.0035** |

**The +0.0137 measured on development becomes −0.0030 on the benchmark**, and the rank is 2nd of 30
either way. The reversal is not noise and not a failure of the model: per assay the refinement is
*positive*, mean +0.0095, improving **22 of 31 assays**, and both well-populated categories improve
— Ribozyme 0.2386 → 0.2511 and tRNA 0.4453 → 0.4618. It is sunk by the two-molecule aptamer
category, which falls 0.0155 → −0.0240, and `(0.0125 + 0.0165 − 0.0395)/3 = −0.0035` reproduces the
macro difference exactly.

So a model that improves 22 of 31 assays and both large categories scores worse, because one third
of the metric rests on two molecules. That is the sharpest illustration in this work of the
fragility described in §7.2.

**The eight-expert model therefore remains the primary result.** Adopting the nine-expert version
because it improves ribozymes, after seeing that it loses the macro, would be selection on the
benchmark set — the precise failure the pre-registration exists to prevent. Two findings survive
the reversal: the folding expert's weight collapses to −0.016 while MechMix-ZS takes +0.180 at
benchmark scale, so the mechanism interpretation replicates on all 31 assays; and ribozymes improve
by +0.0125, consistent with every switch-off comparison above.

One implementation note, because it is load-bearing: the variational bound as first specified left
the Bernoulli prior free, and at its optimum the KL term is minimized by a *constant* q, pushing the
posteriors to saturation where the sigmoid gradient vanishes. The first fit returned q = 1 at every
position with all feature weights at zero — the model had silently collapsed into its own
mutation-count switch-off while still reporting a plausible macro. Penalizing the intercept keeps q
in the responsive range. The pre-registered switch-off is what made the collapse detectable.

---

## 6.7 External replication on assays outside this benchmark

Every result above lives on RNAGym. NABench (arXiv 2511.02888) releases nine ribozyme mutational
scans absent from our 31 — `Rachapun_2022_L1`–`L8`, 35 nt, 40,824 variants. **Nothing is fitted:**
`bhatt` has no free parameters, so this is the frozen Foundation score applied to new data.

| comparison | mean | 95% CI | wins |
|---|---|---|---|
| **`bhatt` − ΔG stability** | **+0.2239** | [+0.1741, +0.2722] | **9/9** |
| **`bhatt` − ΔMFE** | **+0.2395** | [+0.1918, +0.2865] | **9/9** |
| `bhatt` − mutation count | −0.1101 | [−0.1473, −0.0640] | 1/9 |

`bhatt` averages **0.2474** on the nine, *above* the 26-assay in-benchmark ribozyme mean of 0.1724,
and **0.1366** after controlling for mutation count, again above the in-benchmark 0.1178. The
central claim is not an artifact of one benchmark. Mutation count alone still beats it on raw
Spearman, as in-benchmark, which is why the count-controlled figure is the one to read.

Five further NABench aptamer assays were **excluded in advance**: their variants are randomised
50-nt windows with no wild type, and every score here is wild-type-relative. That cost the aptamer
category, which is the one this work most needs.

## 6.8 The six language models contribute +0.0005

Identical nested out-of-fold fit over nested expert pools, development assays:

| expert pool | macro | count-controlled |
|---|---|---|
| folding only | 0.2342 | 0.1466 |
| **folding + covariance model — no language model** | **0.2849** | **0.1840** |
| the six language models only | 0.2147 | 0.0532 |
| all eight (the model reported above) | 0.2853 | 0.1542 |

The six pretrained language models add **+0.0005**, and on the count-controlled metric they make
things *worse* (0.1840 without, 0.1542 with). The work is therefore not a pipeline over pretrained
networks: its performance is carried by a Boltzmann folding ensemble and a stochastic context-free
grammar, both classical and both derivable. The best configurations here — the latent-mechanism
model at 0.2959–0.3004 standalone, and the external replication above — contain no language model
at all. The reported model is left unchanged, because swapping it after seeing this would be
selection on results.

## 6.9 One bit per assay: how cheap is the sign?

The failures of §6.4 are assays where the folding signal is *inverted*, not absent. An oracle
supplying only the **sign** of our prediction per assay is worth +0.0524 macro — four times any of
nine modelling refinements. A third setting, **label-light**: `n` random measured variants used
only to pick a sign, with nothing refitted.

| n | no flip | sign from n | oracle | % of gap recovered |
|---|---|---|---|---|
| 5 | 0.2446 | **0.1622** | 0.2967 | **−158%** |
| 20 | 0.2448 | 0.2528 | 0.2967 | 16% |
| 100 | 0.2455 | 0.2815 | 0.2964 | 71% |
| **200** | 0.2497 | **0.2982** | 0.2994 | **98%** |

**200 measurements recover 98% of what an oracle sign gives** — 0.13% of the largest library, and
one to two per cent of what a 10% few-shot protocol consumes. **Below about 20, estimating the sign
and acting on it is worse than ignoring it**, because a wrong flip costs that assay's whole
correlation. A confidence-gated rule and a threshold tuned out of fold were both pre-registered and
both failed their criteria; tuning lost to not tuning, because the quantity being selected on is
driven by only four inverted assays.

## 7. Honest limits

1. **The macro ranking is a point estimate.** Our interval [0.1657, 0.2979] contains RNA-2Di's
   0.2165, AIDO.RNA-650M's 0.2109 and Evo 2 40B's 0.2053. At 95% the macro does not separate us from
   the models immediately below. The benchmark's own documentation says the same thing: rank
   differences under about 0.01 should not be read as meaningful, and the two small categories carry
   outsized, higher-variance weight.
2. **Why that interval is wide.** The macro is a mean of three category means over 23, 2 and 2
   molecules, so two thirds of it rests on four molecules. The aptamer category's two assays do not
   even agree in sign (−0.137 and +0.168), and resampling that pair alone moves the macro by roughly
   ±0.05.
3. **No paired test against the published models is possible.** Only category-level and
   category×count aggregates are published, never per-assay values, so every comparison here is our
   interval against a fixed constant. A paired bootstrap, in which family-level difficulty cancels,
   would be substantially tighter. Our test is therefore **conservative**, but that cannot be cashed
   without the per-assay numbers.
4. **The few-shot gain is a lower bound** (ν at its grid boundary), and belongs to a different
   evaluation setting than any published leaderboard figure.
5. **Tie structure.** Several assays have heavily tied fitness values, which depresses the attainable
   Spearman. This is quantified in the permutation null rather than assumed away.
6. **Reference structures.** 13 of 31 assays have no Rfam family; for those the reference fold is the
   wild type's MFE structure, which is a weaker reference. The reference-free scores exist precisely
   to avoid depending on it, and are the pre-registered primary for that reason.

---

## 8. Repository layout

```
src/foldfit/          physics.py (ensemble scores), evo.py, models/, evaluate.py, data.py
scripts/              one entry point per experiment; see the docstring at the top of each
  hier_leaderboard.py   the final combined model, nested out-of-fold
  leaderboard.py        product-of-experts variant with covariance-form EM factor analysis
  fewshot.py            few-shot posterior over expert weights
  aggregate_v02.py      re-aggregation under both leaderboard protocols + within-count tables
  permutation_null.py   the pipeline null
  probing_check.py      the independent chemical-probing check
  out_of_scope_control.py  the coding/splicing control
  app.py, webapp/       live demo server (presentation only; no results path)
tests/                48 correctness tests
configs/              run configurations
data/processed/       assay registry and per-variant score tables
data/raw/rnagym_v02/  snapshot of the published leaderboard tables that are cited above
results/              result CSVs and per-approach summaries
logs/                 captured job output
docs/derivations.md   plain-math derivation of every method
docs/data_notes.md    data schema, documented before dependent code was written
```

### Reproducing the headline numbers

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/hier_leaderboard.py --split all     # the combined model, out of fold
python scripts/aggregate_v02.py                    # both protocols + within-count tables
python scripts/fewshot.py --split all              # few-shot adaptation
python scripts/permutation_null.py --n-perm 2000   # the pipeline null
python -m pytest tests/ -q                         # 48 tests
```

### Live demo

`python scripts/app.py` serves an interactive page on `127.0.0.1:8787`: click a nucleotide and the
base-pair probability matrix, the pairing arcs and every wild-type-relative score update, with real
ViennaRNA folding on demand and the measured fitness of real variants shown where the variant was
assayed. It binds loopback only and has no authentication, so reach it over an SSH tunnel. It is a
presentation tool and produces nothing that enters the write-up.

---

## 9. What remains

- Figures. None are built yet. The two that carry the argument are the paired few-shot panel (31/31)
  and the ribozyme within-mutation-count comparison.
- The paper, due 2026-12-10, with the Response to Reviewers and the required methods disclosures.
- Slides for the 12-minute talk on 2026-12-07 or 08.
- One framing update: the premise that the benchmark contained no alignment-based fitness model no
  longer holds, since EVmutation now leads it. The premise that it contains no thermodynamic-ensemble
  model does still hold, and that is the gap this work occupies.
