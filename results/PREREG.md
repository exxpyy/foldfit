# FOLD-FIT pre-registration

Written 2026-10-25, **before any physics, evolutionary or model score was computed and before any model prediction was compared with fitness data**. Ege may revise the criteria before the held-out evaluation runs; any revision is logged in `results/log.md` with the date and the reason, and it must happen before held-out numbers are seen.

## 1. Assays and split

- **Eligible assays:** the 31 RNAGym fitness assays whose readout is the RNA's own function (26 ribozymes, 3 tRNAs, 2 aptamers). The 39 mRNA-coding and splicing assays are out of scope.
- **Family groups:** 15 groups (`scripts/build_registry.py: FAMILY_GROUPS`). Related RNAs share a group, and groups never straddle the split. The grouping is conservative: HDV, CPEB3 and drz-agam are one group (HDV-like), and twister and twister-sister are one group.
- **Procedure:** shuffle the groups with numpy seed 562, incrementing the seed until the constraints hold. The constraints are:
  - tRNA and glmS sit on opposite sides;
  - one aptamer group sits on each side;
  - held-out has 9–12 assays, at least 3 of them with ≥ 1000 double mutants.
  Seed **579** was the first accepted.
- **Held-out (10 assays, 5 groups):** GFP aptamer; HDV-like (Beck_2022, Roberts_2023_cepeb3, Zhang_2020_cpeb3, Roberts_2023_HDV, Kobori_2015_j12, Kobori_2015_p4); glmS (Andreasson_2020); hairpin (Roberts_2023_hp); pistol (Kobori_2018).
- **Development (21 assays):** everything else. The per-assay list is in `data/processed/assay_registry.csv`.
- All exploration, failure analysis and design choices use development assays only. Held-out assays are scored once, with frozen code and hyperparameters.

## 2. Reference structures (fixed before scoring)

`scripts/build_references.py`.

- **Accepted Rfam hit:** cmscan the WT against 20 candidate Rfam CMs. Accept the best hit if E ≤ 1e-3 and the family matches the annotated RNA type, or E ≤ 1e-5 otherwise.
- **Building the structure from a hit:**
  - inside the hit, the cmalign consensus applies: canonical nested pairs are enforced and the other covered positions are forced unpaired;
  - outside the hit, positions fold freely (constrained MFE);
  - pseudoknot pairs are dropped, since ViennaRNA cannot represent them.
- **No accepted hit:** use the WT MFE, flagged `mfe_fallback`.
- **Result:** 18 assays have Rfam-based references and 13 use `mfe_fallback`. Results are always also reported separately by reference source.

## 3. Foundation scores and the go/no-go criterion

Scores are relative to WT and oriented so that **higher = predicted fitter** before any correlation:

| Score | Definition |
|---|---|
| S1 | −ΔG_ensemble |
| S2 | Δ log P(all reference pairs) |
| S3 | Δ(1 − ensemble defect) |
| S4 | −ΔMFE |
| soft(γ) | Δ[log Z_soft − log Z], with γ ∈ {0.5, 1, 2} kcal/mol per agreeing nucleotide |

Other Foundation inputs:
- **PSSM:** profile-HMM log-odds, available only where RNAGym ships an Rfam HMM.
- **Published LM scores:** 8 models in RNAGym `model_predictions.zip`.

**Variants structurally incompatible with s\*** (S2 = −∞) are ranked last for S2 and counted.

**Best LM:** the language model with the highest median signed Spearman on development assays.

**Go if either holds on held-out assays:**
- S3's signed Spearman exceeds the best LM's in ≥ 6 of 10 held-out assays; or
- the partial Spearman of S3 given the best LM is > 0, with a bootstrap 95% CI excluding 0, in ≥ 6 of 10.

## 4. Combined Approach 4 + 5 model ("MechMix"): fixed specification

The derivation is in `docs/derivations.md`.

**Data:** variants with 1 or 2 substitutions. y is rank-based inverse-normal transformed within each assay.

**Generative model (per assay, positions p = 1..L):**
- z_p ~ Bernoulli(π): z_p = 1 means "position p matters beyond the folding ensemble".
- Latent fitness: φ_i = S(x_i) + δ · Σ_{p ∈ M_i} z_p, with δ ≤ 0 shared within the assay.
- Observation: y_i ~ Normal(h(φ_i), σ²), with h(φ) = b0 + b1·sigmoid(k·φ + c), b1 > 0, k > 0.

**Inference:** variational EM with a mean-field q(z) (exact when only singles are used). The ELBO must never decrease. 10 random restarts; keep the best ELBO.

**Hyperparameters chosen on development assays only:** the ensemble score S, chosen from {S2, S3, soft(0.5), soft(1), soft(2)} by median development Spearman on 1–2-substitution variants. Nothing else is tuned.

**Switch-off models:**
- *ensemble-only:* π = 0;
- *site-only:* S ≡ 0.

**Reference baseline:** an additive global-epistasis model, φ_i = Σ_{m ∈ M_i} β_m with the same h.

### Tests

**Identifiability (must run first, on simulated data from development assays):** simulate y from the fitted model with known z. Proceed only if z recovery has AUROC ≥ 0.8 at the fitted noise level.

**T1, mechanism model:**
- 5-fold CV over variants (seed 562), scored by held-out per-variant log predictive density.
- Compared against ensemble-only, site-only and additive global-epistasis.

**T2, double mutants and rescue (Approach 5):**
- Fit on single mutants only, then predict every double.
- *Measured epistasis:* ε_AB = y_AB − ŷ_AB^additive, with the additive global-epistasis model fit on the same singles.
- *Predicted epistasis:* ε̂_AB = ŷ_AB^model − ŷ_AB^additive.
- *Metrics:*
  - Spearman(ŷ, y) over doubles;
  - Spearman(ε̂, ε);
  - rescue AUROC.
- *Rescue events:* doubles in the top 5% of ε, among doubles whose worse single is in the bottom quartile of singles.
- *Comparators:*
  - Evo 2 7B, with ε̂ = s_AB − s_A − s_B;
  - ensemble-only;
  - ΔMFE-only (S4).

**T3, biology:**
- per-assay fraction of positions with E[z_p] > 0.5;
- fraction of deleterious singles (bottom quartile) that fall at site positions;
- *development sanity check:* tRNA anticodon residues have higher E[z_p] than other positions (one-sided Mann–Whitney, pooled over development tRNA assays). The anticodon is defined as loop offsets 2–4 of the second hairpin of the reference cloverleaf (Sprinzl positions 34–36). *Amended 2026-10-25, before any MechMix result existed:* the original definition ("aligned to tRNA CM consensus positions 34–36") is off by one, because Rfam consensus numbering is not Sprinzl numbering. It gave CUA for tRNA-Arg(CCU), whereas the structural rule recovers the known anticodons (CCU in Domingo/Li, UUA for the SUP4-o suppressor in Guy);
- *held-out:* glmS residues within 4 Å of GlcN6P in PDB 2Z75 are enriched among site calls (one-sided Fisher test);
- measured rescue events are classified as pair-restoring (A and B form a reference pair and the double restores a canonical pair) or distal; report the fraction and the model's AUROC within each class.

### Success criteria (held-out assays, evaluated once)

- **C1:** median over held-out assays of the per-variant Δ log predictive density (MechMix − the better switch-off) > 0, with a bootstrap-over-assays 95% CI excluding 0.
- **C2:** on held-out assays with ≥ 1000 doubles, MechMix's epistasis Spearman is > 0 in ≥ 4 of 6, exceeds Evo 2's in ≥ 4 of 6, and the median rescue AUROC is > 0.6.
- **C3:** glmS GlcN6P-contact enrichment among site calls, one-sided Fisher p < 0.05.

All three are reported whatever the outcome.

---

# Amendment 1 — 2026-11-29

**Written before any held-out assay was scored.** At the time of writing, `data/processed/scores/`
and `data/processed/cm_scores/` contain development assays only; no held-out variant has been
folded, no held-out score computed, and no held-out number seen. Evidence for every change below
comes from development assays or from published sources. Ege approved the change of primary score
on 2026-11-29.

## A. Evaluation protocol: match the RNAGym leaderboard exactly

The original pre-registration did not state an aggregation rule, and our Foundation summary used a
*median over assays*. The published leaderboard (v0.1.1) uses the **mean of three RNA-type means**
(Ribozyme n=26, tRNA n=3, Aptamer n=2), signed Spearman, over **every** variant in each assay.

1. The reported metric is now the leaderboard's: signed Spearman per assay, mean within RNA type,
   unweighted mean of the three type means. `scripts/rnagym_leaderboard_eval.py`.
2. **All variants are scored**, not the previous "all singles and doubles plus 5000 higher-order".
3. Our harness reproduces the published type means to four decimals for Evo 2, RNA-ERNIE, NT,
   Evo 1.5, Evo 1 and GenSLM. RNA-FM and RiNALMo do not match because RNAGym rescored them for
   v0.1.1; our cached copies are superseded and are **excluded from all comparisons**.

## B. Primary zero-shot score: S3 -> ensemble Bhattacharyya (`bhatt`)

**Change.** The primary score becomes the reference-free ensemble Bhattacharyya coefficient
between the variant's and the wild type's per-nucleotide pairing-state marginals. S3, soft(gamma)
and `overlap` become declared secondaries.

**Why.** `scripts/reference_quality.py` shows the Rfam-derived reference s* is thermodynamically
implausible: median P(s*)/P(s_MFE) = 1e-5.1, falling with length (Spearman(length, log10 ratio)
= -0.653, p = 0.0033, n = 18), reaching 1e-44 to 1e-50 for the long ribozymes. Every
reference-anchored score inherits that problem. On development assays S3 reaches macro 0.13
against 0.22 for `bhatt`, and S3 is negative on several assays.

**Properties that matter for the test.** `bhatt` has **no free parameters and no reference
structure**, so it needs no tuning and is directly comparable with the published leaderboard. Its
only input is the wild-type sequence.

## C. New evidence source: Rfam covariance models

`scripts/cm_scores.py` adds the Infernal CM bit-score difference as an evolutionary comparator.
This was always in the Foundation plan in PROJECT.md and had simply never been run. It is a
precomputed log-likelihood ratio from a published model; nothing is trained. 18 of 31 assays have
an Rfam family; the other 13 get NaN. Disclosure: for natural RNAs the wild type is probably
represented in the alignment the CM was built from, as is standard for evolutionary predictors.

## D. Co-primary metric: correlation controlling for mutation count

**Addition.** Alongside the leaderboard's raw Spearman we pre-declare a second metric: Spearman
partialling out the number of substitutions, by rank residualisation
(`scripts/count_confound.py`).

**Why.** 99.4% of RNAGym ncRNA variants are multi-mutants and mutation count alone predicts
fitness, so the raw metric rewards counting. On development assays Nucleotide Transformer retains
only 33% of its signal under this control (and -0.006 on 3+-mutation libraries) against 58-64%
for our folding scores. Both metrics are reported for every model, whatever the outcome.

## E. Comparators, named in advance

- **Evo 2 (7B)**, the comparator named in the submitted proposal.
- **The best language model on development assays** under the leaderboard metric, the rule in the
  original pre-registration. On current development data that is RNA-ERNIE; it is fixed to
  whichever model wins once all 21 development assays are scored, and that name is recorded here
  before the held-out run.
- **The Rfam covariance model**, where a family exists.
- Stability-only baselines S1 and S4, as originally pre-registered.

## F. Success criteria, revised for statistical power

The original criterion ("S3 beats the best LM in >= 6 of 10 held-out assays") and the proposal's
("a majority of held-out families") are both weak: the held-out set has only **5 family groups**,
so a majority-of-families sign test has a best achievable one-sided p of 1/32 = 0.031, and one
group (HDV-like) holds 6 of the 10 assays. Replacement:

1. **Primary.** On the 10 held-out assays, `bhatt` beats both stability-only baselines (S1, S4)
   and its partial Spearman given Evo 2 is positive, each judged by a bootstrap over assays
   within RNA type with a 95% CI excluding zero. Reported on both the raw and the
   count-controlled metric.
2. **Secondary.** Per-family effect sizes with confidence intervals, reported for all 5 groups
   rather than reduced to a win/loss tally.
3. The macro over type means is reported, with the explicit caveat that held-out contains one
   aptamer assay carrying a third of that weight.
4. A paired per-assay Wilcoxon is reported alongside every bootstrap, and **where the two
   disagree, both are reported and the per-assay test is treated as the conservative one.**

## G. Aim 2: MechMix becomes a spike-and-slab

`src/foldfit/models/spikeslab.py` replaces the single shared penalty delta with a per-position
effect beta_p under a Gaussian slab, making the per-position additive model a member of the same
family (pi = 1) rather than an outside competitor.

1. **Primary test:** held-out log predictive density of the full model against `site_only`
   (alpha = 0), under **position-level** cross-validation. This asks whether the folding ensemble
   predicts the effect of mutating a nucleotide never seen mutated.
2. Variant-level CV is reported alongside it; the two answer different questions.
3. **Hard latent labels are replaced by continuous effects.** On development data pi goes to 1.0,
   which with ~200 variants per position is the correct answer rather than a failure: essentially
   every position has some detectable beyond-fold component. Site enrichment is therefore tested
   by ranking positions on beta_p, not by thresholding a binary label.
4. The identifiability gate (simulated recovery AUROC >= 0.8) is unchanged.

## H. Unchanged

The hypothesis, the dev/held-out split and its seed, the family grouping, the reference-structure
procedure, the scope (structured ncRNAs; mRNA and splicing out of scope), Aim 3's definitions of
rescue, pair-restoring and distal, and the rule that held-out assays are scored exactly once.

## I. Known development-set outcomes that the held-out run will test

Recorded now so they cannot be re-interpreted later: on development assays the distal-rescue
criterion **failed** (AUROC 0.51, chance), while pair-restoring rescue was near-perfect
(AUROC ~1.0 against Evo 2's 0.62). Aim 3 is reported as a partial success with the distal result
stated as a negative finding.

## E-bis. Best development language model, fixed before the held-out run (2026-11-29)

Computed on the 20 rescored development assays under the leaderboard metric, before any held-out
variant was scored:

| model | dev macro |
|---|---|
| **RNA-ERNIE** | **0.2043** |
| Nucleotide Transformer | 0.1812 |
| Evo 2 (7B) | 0.1678 |
| Evo 1.5 | 0.1270 |
| Evo 1 | 0.0352 |
| GenSLM | -0.0596 |

**The "best development language model" comparator required by the original pre-registration is
therefore RNA-ERNIE.** Evo 2 (7B) remains the comparator named in the submitted proposal. Both are
reported on held-out. (Soo_2021 was still folding when this was fixed; it is one of 17 development
ribozymes and cannot change the ranking, whose nearest gap is 0.023.)

---

# Amendment 2 — 2026-11-30

Written before any held-out variant score was read. At this moment 30 of 31 assays are folded
(`Kobori_2015_ribozyme_j12` still running) and no held-out Spearman has been computed or displayed.
This amendment corrects two statements in Amendment 1 about how the held-out split is weighted. It
changes no score definition, no primary score, and no success criterion.

## G-bis. The held-out macro is a two-type average, so the single aptamer carries half of it

Amendment 1 section F3 required the caveat that held-out "has one aptamer assay, which carries a
third of the macro." That is wrong. The held-out split is:

| RNA type | assays | variants |
|---|---|---|
| Ribozyme | 9 | 234,803 |
| Aptamer | 1 (`Tome_2014_GFP_aptamer`, 417 variants) | 417 |
| tRNA | **0** | 0 |

The leaderboard metric is an unweighted mean over the RNA-type means that exist. With no tRNA
assay, the held-out macro is the mean of two numbers, so `Tome_2014_GFP_aptamer` — 417 variants,
0.18% of the split — carries **half** the headline figure. The required caveat is corrected to one
half, and `scripts/final_eval.py` is corrected to print that.

Consequence, pre-specified here: **the held-out macro over type means is reported but is not the
inferential basis for any claim.** The nine-ribozyme mean, already present in `final_eval.py` as
the "Ribozymes only" section, is the held-out readout we interpret, because it is the one quantity
the split actually has the composition to support. This is a demotion of our own headline number,
not a promotion of a better-looking one; we do not yet know which is higher.

## H-bis. The within-type bootstrap overstates precision; a family-group bootstrap is added

Amendment 1 specified a bootstrap resampling assays within RNA type. The held-out split has 10
assays in only 5 family groups, and 6 of the 10 are a single group:

| family group | assays |
|---|---|
| HDV-like (HDV, CPEB3, drz-agam) | 6 |
| glmS | 1 |
| pistol | 1 |
| hairpin | 1 |
| GFP aptamer | 1 |

Resampling assays independently treats six related HDV-like ribozymes as six independent
observations, which they are not — they share a fold, and `Beck_2022` and `Roberts_2023_cepeb3`
have identical length and variant count. The pre-registered interval is therefore
anti-conservative.

Pre-specified addition: every held-out bootstrap is reported **twice** — the pre-registered
within-type resampling, and a cluster bootstrap resampling whole **family groups** with the assays
inside them. Where the two disagree, **the family-group bootstrap is the one we interpret**, and
the paired per-assay Wilcoxon remains the conservative check alongside both. With 5 clusters the
cluster interval will be wide; reporting a wide interval honestly is the point.

No success criterion is relaxed: a claim passes only if it passes under the family-group bootstrap.
This makes the pre-registered test harder, not easier.

---

# Amendment 3 — 2026-11-30: Aims 2 and 3 fixed before their held-out run

**Status when written.** The zero-shot held-out evaluation has happened (`results/log.md` section
12), so held-out per-assay Spearman values of the zero-shot scores have been seen. **No Aim 2 or
Aim 3 quantity has been computed on any held-out assay:** no spike-and-slab fit, no cross-validated
log predictive density, no epistasis or rescue statistic, no glmS position test. None of the
section 12 numbers enter anything below. Ege approved these decisions on 2026-11-30 ("go with your
recommendation"). Development evidence for each choice is in `results/log.md` section 13.10 and in
`results/aim23_dev.json` (`scripts/aim23_tests.py --split dev`).

The model is the spike-and-slab of Amendment 1 G (`src/foldfit/models/spikeslab.py`), with
S = `bhatt` (the Amendment 1 B primary score) standardised within the assay, on variants with 1-2
substitutions, y rank-inverse-normal transformed within the assay.

## J. Aim 2: G.1 is the primary test; C1 is secondary

1. **Primary (G.1):** per-variant held-out log predictive density, **full − site_only**, under
   5-fold **position-level** cross-validation (seed 562, `scripts/run_spikeslab.py`).
2. **Never-seen positions are scored with the model's integrated predictive density**, i.e. β_p
   is integrated over its prior N(0, τ²) (`spikeslab.predict_integrated`, 40 Gauss–Hermite
   nodes; `run_spikeslab.py --unseen integrate`). The plug-in rule (β_p = 0), which the code used
   when Amendment 1 G was written, is reported alongside. Reason, from development data only: the
   plug-in drops τ² from the predictive and makes every model with position effects
   over-confident exactly where it knows least (log 13.10).
3. **Pass:** the median over the 10 held-out assays is > 0 **and** the family-group cluster
   bootstrap 95% CI of that median excludes 0 (Amendment 2 H-bis). The assay-level bootstrap and a
   two-sided paired Wilcoxon are reported with it. 2000 resamples, seed 562.
4. **C1 (secondary):** the same statistic against the better switch-off per assay,
   max(ensemble_only, site_only). Variant-level CV (G.2) and the fold share of explained latent
   variance (a lower bound, log 13.10) are reported as well.

## K. Identifiability gate, as applied to this model

Per assay: simulate y from the assay's own full fit (fitted α, τ, σ, readout; π_sim = fitted π,
or 0.2 when the fitted π lies outside [0.05, 0.95]), refit, and require AUROC(q_p, z_p) ≥ 0.8
over observed positions. The gate governs the **position-level biological readout (C3)**: if
`Andreasson_2020_ribozyme` fails it, C3 is still reported but is marked uninterpretable. G.1 and
C2 are predictive tests and are reported on every eligible assay whatever the gate says.

## L. C2 restated for the spike-and-slab

- **Assays:** held-out assays with ≥ 30 singles and ≥ 1000 doubles. These are six:
  Andreasson_2020, Beck_2022, Roberts_2023_cepeb3, Roberts_2023_HDV, Roberts_2023_hp,
  Zhang_2020_cpeb3.
- **Model prediction:** the full model is fit on **singles only**. Its predicted epistasis for a
  double AB is the only non-additive term in its latent fitness, ε̂_AB = α̂ (S_AB − S_A − S_B),
  with α̂ from that singles-only fit.
- **Measured epistasis:** ε_AB = y_AB − y_A − y_B, on doubles whose two singles were both measured.
- **Rescue:** one single in the bottom quartile of the assay's singles, and y_AB ≥ max(y_A, y_B) +
  0.5. AUROC of ε̂ among eligible doubles, computed when an assay has ≥ 3 rescue events.
- **Comparator:** Evo 2 (7B), ε̂ = s_AB − s_A − s_B, on the same doubles.
- **Pass (thresholds unchanged from the original C2):** Spearman(ε̂, ε) > 0 in ≥ 4 of 6; it exceeds
  Evo 2's in ≥ 4 of 6; the median rescue AUROC > 0.6.
- **Changed, and why:** the original ε and rescue definition used an additive global-epistasis
  readout borrowed from the ensemble-only fit, which the 2026-10-25 development analysis showed
  to be flawed (h nearly flat where that fit is weak, so h⁻¹ clips many singles to one value; log,
  "These T2 numbers should not be used"). The definitions above need no fitted readout. They are
  the `scripts/t2_robustness.py` definitions, examined on development data on 2026-10-25.
- Reported as secondary: rescue AUROC separately for pair-restoring and distal rescues
  (Amendment 1 I).

## M. C3 restated for continuous position effects

On `Andreasson_2020_ribozyme`, with the full model fit to all its 1-2-substitution variants:
one-sided Mann–Whitney test that |q_p β_p| (the posterior mean beyond-fold effect size) is larger
at the residues within 4 Å of GlcN6P in PDB 2Z75 than at the other observed positions. The 7
contact residues are fixed in `data/processed/site_annotations_glmS.csv` (assay positions 7, 8,
33, 48, 49, 63, 64), which was built from the crystal structure alone. **Pass:** p < 0.05.
The AUROC and the signed version (−q_p β_p, "more harmful than the fold predicts") are reported
alongside. This replaces "enrichment among binary site calls (Fisher)", because Amendment 1 G.3
replaced binary calls with a β ranking.

## N. Known development outcomes (recorded before the held-out run)

From `results/aim23_dev.json`, 21 development assays:

| test | development result |
|---|---|
| G.1, integrated (primary rule) | median +0.056; assay CI [+0.005, +0.075]; group CI [+0.014, +0.078]; 16/21; Wilcoxon p = 0.022 — passes |
| G.1, plug-in | median +0.056; group CI [+0.002, +0.171]; 15/21 — passes |
| C1, integrated | median −0.013; group CI [−0.016, +0.013]; 9/21 — fails |
| C1, plug-in | median −0.123; 2/21 — fails |
| identifiability gate | 17/21 pass (fails: Domingo, fam1b1 0.75, Peri undefined, Pitt) |
| C2 (16 assays) | ε Spearman > 0 in 14/16; > Evo 2 in 12/16; median rescue AUROC 0.626 (Evo 2 0.544) — passes |
| C3 procedure on the tRNA anticodon (Li_2016, the only tRNA with anticodon variants) | p = 0.0006, AUROC 0.96 |

A caveat that the held-out run will test: the singles-only α̂ is poorly determined. It sits at its
bound (±10) on 5 of 16 development assays and is negative on 4, which flips the sign of ε̂ there.
That is the model's prediction and it is scored as such.

## O. Execution

Code frozen at the git commit that adds this amendment. Run once, in this order:

    python scripts/run_spikeslab.py --split held-out --score bhatt --workers 10
    python scripts/run_spikeslab.py --split held-out --score bhatt --workers 10 --schemes position --unseen integrate
    python scripts/aim23_tests.py --split held-out --workers 10 --one-shot

`aim23_tests.py` refuses to run on held-out without `--one-shot` and refuses a second run.
Everything it prints is copied to `results/log.md`, whatever the outcome.

---

# Amendment 4 — 2026-11-30: a combined model, fixed on development data, evaluated once

**Status and disclosure.** Written after the zero-shot held-out evaluation (log section 12), so the
held-out per-assay Spearman of each component below has been seen. **Any held-out result for the
combined model is therefore post-hoc relative to the original pre-registration and is labelled
that way everywhere.** The idea of combining the three evidence sources was raised after that
evaluation, at Ege's request to aim for a competitive leaderboard result (2026-11-30). To keep the
choice from being steered by held-out numbers:

1. **Components:** one representative per evidence source, each fixed before any held-out number
   existed: `bhatt` (fold; Amendment 1 B), `cm` (evolution; Amendment 1 C), `lm_RNAErnie`
   (language model; Amendment 1 E-bis). No other score is added or swapped in.
2. **The primary combiner has no free parameters.**
3. The primary combiner was chosen among three, by development macro alone, before this amendment
   (`scripts/combine_experts.py`, `results/combine_experts_dev.csv`). All three are reported.

## P. The model

Within an assay each component and the fitness are rank-inverse-normal transformed (rint). Each
transformed component is read as a noisy linear measurement of a latent fitness,
x_k = a_k f + e_k, e_k ~ N(0, ψ_k), f ~ N(0, 1), so E[f | x] ∝ Σ_k (a_k/ψ_k) x_k: a product of
Gaussian experts. A component with no score for an assay or a variant drops out of the product.

- **`poe_equal` (primary):** equal weights, the mean of the available transformed components.
  No parameters, no fitness labels of any assay.
- `poe_fa` (secondary): a_k/ψ_k from one-factor analysis fit by EM on each assay's component
  scores alone (unsupervised).
- `poe_hier` (secondary): weights from Bayesian linear regression with RNA-type-specific
  deviations, fit on all 21 development assays, frozen in `configs/combine_experts.json`
  (λ = 0.03; weights bhatt 0.132, cm 0.223, RNA-ERNIE 0.111, nearly identical across types).

## Q. Development outcomes (recorded before the held-out run)

| model | Ribozyme (17) | tRNA (3) | Aptamer (1) | dev macro | count-controlled |
|---|---|---|---|---|---|
| **poe_equal** | 0.213 | 0.466 | 0.209 | **0.296** | 0.173 |
| poe_hier (leave-one-family-group-out) | 0.207 | 0.448 | 0.215 | 0.290 | 0.172 |
| poe_fa | 0.216 | 0.404 | 0.209 | 0.276 | 0.165 |
| bhatt | 0.147 | 0.282 | 0.275 | 0.234 | 0.147 |
| RNA-ERNIE | 0.130 | 0.416 | 0.068 | 0.205 | 0.096 |

## R. Held-out tests (run once; `scripts/eval_combined.py --split held-out --one-shot`)

The readout is the nine-ribozyme mean (Amendment 2 G-bis); every interval is the family-group
cluster bootstrap (Amendment 2 H-bis), 5000 resamples, seed 562, with the paired Wilcoxon beside it.

1. **Primary:** `poe_equal` − RNA-ERNIE and `poe_equal` − Evo 2 (7B). Passes if both cluster CIs
   exclude 0.
2. **Complementarity:** `poe_equal` − `bhatt` and `poe_equal` − `cm`. Reported whatever the
   outcome; a combination that does not beat its best component is reported as such.
3. The count-controlled version of each, the held-out macro (with its G-bis caveat), and the
   secondary combiners.

## S. Full-benchmark number (exploratory, by PROJECT.md rule 1)

`poe_equal` has no parameters, so it can be scored on all 31 assays exactly as the RNAGym
leaderboard scores a zero-shot model and set beside the published table (best published macro:
Evo 2 40B, 0.2120). This number includes the 21 development assays on which the combiner was
chosen, so it is reported as exploratory, never as the confirmatory result.

---

# Amendment 5 (2026-11-30): Approach 3, learned functional-ensemble energetics

**Disclosure.** Written after the held-out results of the zero-shot primary (log §12), of Aims 2
and 3 (Amendment 3, log §14) and of the Amendment 4 combined model (`results/combined_held-out.csv`)
were seen. It is written **before any Approach 3 score exists for any held-out assay**: θ̂ and γ̂
were fit on development assays only, and the leave-one-family-group-out (LOGO) fits used dev
assays only. Every Approach 3 held-out result is therefore labelled post-hoc in the log and paper.

## T. The frozen model

`configs/energetics.json` (sha256 `0725c3b81db383620d00ccc3deb387e1423a7ddc47f534381fe83795fdb4dd25`),
MAP on all 21 dev assays, 300 variants per assay, prior θ_k ~ N(0, 0.5²), as in APPROACHES.md
Approach 3 and `docs/derivations.md` §11:

| unp_A | unp_C | unp_G | unp_U | pair_AU | pair_CG | pair_GU | γ |
|---|---|---|---|---|---|---|---|
| −0.20 | +0.30 | +0.16 | −0.30 | +0.20 | −0.30 | +0.36 | 0.66 |

**Identifiability (found while freezing, before held-out).** A nucleotide is either paired or
unpaired, so for a fixed sequence #unpaired A = n_A − #AU, #unpaired C = n_C − #CG,
#unpaired G = n_G − #CG − #GU, #unpaired U = n_U − #AU − #GU. The n_b are constant over
structures and cancel from P_θ(s | x), so the score depends on θ only through three effective
pair corrections:

  AU_eff = θ_AU − θ_A − θ_U = **+0.70**,  CG_eff = θ_CG − θ_C − θ_G = **−0.76**,
  GU_eff = θ_GU − θ_G − θ_U = **+0.50** kcal/mol per pair,

and the Gaussian prior picks the minimum-norm θ along the other four directions. The
interpretation ("which energy rules are wrong") is stated in these three numbers. The Laplace
SDs in the config are not used (the Hessian along the prior-only directions came out
degenerate on the 0.01 kcal/mol grid). Their uncertainty is the spread across the ten LOGO fits.
The fitted model is unchanged by this: the map θ → score is the same.

## U. Development outcome (LOGO; recorded before any held-out Approach 3 score)

Each dev assay is scored by a θ fit without its family group (`scripts/eval_energetics.py
--split dev`). For 20 of 21 assays (Soo_2021, 425 nt, was still being scored when this was
written; it is added in the log and does not enter any held-out test):

| | ribozyme mean (16) | macro | soft_learned − soft_turner, ribozymes |
|---|---|---|---|
| soft_learned | 0.121 | 0.199 | **−0.016** [−0.061, +0.007], wins 6/16 |
| soft_turner (θ = 0, same γ) | 0.138 | 0.210 | |
| bhatt | 0.143 | 0.233 | |
| poe_learned (soft_learned, cm, RNA-ERNIE) | 0.196 | 0.265 | poe_learned − poe_equal −0.021 [−0.053, +0.002] |
| poe_equal | 0.217 | 0.297 | |

On dev, the learned corrections do not transfer to unseen families. **Prediction for held-out:
the primary test below fails.**

## V. Held-out test (run once; `scripts/eval_energetics.py --split held-out --one-shot`)

Readout and intervals as in Amendment 4 R: the nine held-out ribozymes, family-group cluster
bootstrap (5000 resamples, seed 562), paired Wilcoxon beside it.

1. **Primary (the Approach 3 switch-off):** soft_learned − soft_turner. Passes if the cluster CI
   lies above 0 (learned energetics improve held-out-family prediction over Turner 2004).
2. Reported whatever the outcome: soft_learned − soft_1.0 (Foundation, γ = 1), − bhatt,
   − Evo 2 (7B), − RNA-ERNIE; the count-controlled versions; the ten-assay means.
3. poe_learned − poe_equal is reported only. poe_equal's held-out scores have already been seen,
   so this comparison cannot be confirmatory.
4. The leaderboard headline stays `poe_equal` (Amendment 4), whatever this run shows, because
   poe_learned was worse on dev.

Held-out scores come from `scripts/score_energetics.py --config configs/energetics.json --split
held-out --one-shot` (one batch job, `scripts/scc/energetics_heldout.sh`, which scores and then
evaluates; neither step will overwrite an existing held-out output).

## W. Full-benchmark number (exploratory)

`scripts/eval_energetics.py --split all`: dev assays scored by their LOGO fit, held-out assays by
the frozen fit, so every assay is predicted by a θ that never saw its family group. Exploratory,
by PROJECT.md rule 1.

---

# Amendment 6 (2026-11-30): an out-of-fold leaderboard number (Approach 1)

**Disclosure.** Post-hoc, written after every held-out result above was seen. Its purpose is not a
new confirmatory test — the pre-registered verdicts in Amendments 1–5 stand as recorded. It is to
produce a 31-assay leaderboard number in which **nothing that predicts an assay has seen that
assay's RNA family**, which Amendment 4 S's exploratory 0.265 cannot claim (the three components
were chosen on the 21 development assays, which are among the 31).

## X. The model (APPROACHES.md Approach 1, in product-of-experts form)

Each expert score is rank-inverse-normal transformed within an assay and read as a noisy linear
measurement of a latent fitness, x_k = a_k f + e_k, e_k ~ N(0, psi_k), f ~ N(0,1), so
E[f | x] = sum_k (a_k/psi_k) x_k up to a positive scale. An expert with no score for a variant or
an assay drops out of the product.

**Expert pool, fixed with no hand-picking:** `bhatt` (our folding-ensemble score), `cm` (Rfam
covariance model) and **all six** RNAGym language models we hold, including `lm_evo1` and
`lm_GenSLM`, which were the worst on development. 255 non-empty subsets.

**Weighting schemes:** `equal` (a_k/psi_k equal: no parameters at all) and `fa` (a_k, psi_k by EM
on that assay's expert scores alone, never its fitness labels, with loadings constrained
a_k >= 0 — see `docs/derivations.md` §14).

**Admissibility:** a candidate must score every assay. `cm` alone covers 18 of 31 (no Rfam family
for the in-vitro-selected ribozymes) and its macro over those 18 beats every complete model, so
allowing partial coverage would make the selection prefer sparse models for the wrong reason.

**Selection:** nested leave-one-family-group-out over the 15 family groups. The (subset, scheme)
maximising the macro over the other 14 groups predicts the assays of the held-out group. RNAGym
has exactly **one tRNA family group**, so when it is held out there is no tRNA assay in training
and the tRNA type mean simply drops out of the inner objective. That is reported, not patched.

## Y. Development outcome (`scripts/leaderboard.py --split dev`, before the 31-assay run)

Out-of-fold over the 21 development assays: macro **0.2819** (Ribozyme 0.2315, tRNA 0.4346,
Aptamer 0.1795), count-controlled 0.1450. Below `poe_equal`'s dev macro of 0.2961, as expected
since that model's components were chosen on these assays; above it on ribozymes (0.2315 vs
0.2132). The selection picks `bhatt, cm, lm_RNAErnie, lm_NT` with equal weights for 12 of 15 folds.

## Z. What the 31-assay run reports

`scripts/leaderboard.py --split all`: the out-of-fold macro over all 31 assays beside the published
leaderboard, with a family-group cluster bootstrap (5000 resamples, seed 562) of the difference
from each comparator. Still labelled **exploratory** under PROJECT.md rule 1, because the held-out
assays' scores were seen before this amendment was written, and because the expert pool and the
two weighting schemes were specified by us. What it does establish, and Amendment 4 S does not, is
that no assay is predicted by a model fitted or chosen with its own family present.

A claim of beating the state of the art rests on this number together with its caveat, never on
the failed confirmatory tests of Amendments 4 R and 5 V.

## AA. Hierarchical form, added before the 31-assay run (2026-11-30, after section Z's result)

Section Z's result is recorded in `results/log.md` §16: out-of-fold macro **0.1997**, below Evo 2
40B's 0.2120. Ribozymes (26 assays) came out at 0.2321 and tRNA at 0.4319, but the two-assay
Aptamer type came out at **−0.065**, and it carries a third of the macro. The cause is the variance
of a hard choice: each aptamer is its own family group, so when one is held out the inner objective
is dominated by 26 ribozymes and selects a ribozyme-shaped model, which scores −0.159 on the GFP
aptamer where `bhatt` alone gets −0.057 and the eight-expert equal product gets +0.047.

The remedy is not to treat the aptamers specially. It is to stop making a hard choice, which is
what APPROACHES.md Approach 1 specifies in the first place:

    y_z,ai = sum_k (mu_k + delta_{c(a),k}) x_ai,k + noise,
    mu_k ~ N(0, tau^2),   delta_{c,k} ~ N(0, lambda^2),   tau = 1

over all eight experts, with each variant weighted 1/n_a so every assay counts equally. MAP (ridge)
with lambda chosen by an inner leave-one-family-group-out loop over
{0.01, 0.03, 0.1, 0.3, 1.0}; nested leave-one-family-group-out for the outer predictions, the same
15 family groups. Partial pooling replaces selection: an expert that carries nothing has its weight
shrunk to zero rather than being switched in or out, and a type with almost no training data has
its deviations shrunk to the global weights rather than inheriting another type's model. No subset
search, no scheme choice, one hyperparameter chosen out of fold.

`scripts/hier_leaderboard.py`; the per-assay Gram assembly that makes the 840 nested fits exact and
instant is checked against the reference fit in `tests/test_hier_leaderboard.py`.

**Development outcome, recorded before the 31-assay run:** out-of-fold macro **0.2853**
(Ribozyme 0.1982, tRNA 0.4705, Aptamer 0.1874), count-controlled 0.1542. Against the development
comparators: +0.119 vs Evo 2 7B and +0.081 vs RNA-ERNIE, both cluster CIs excluding 0; −0.011 vs
`poe_equal`, whose components were chosen on these assays. lambda = 0.01 for 13 of 15 folds.

**What the 31-assay run reports:** the out-of-fold macro beside the published leaderboard, with the
family-group cluster bootstrap against each comparator. Exploratory, with the same status and the
same caveats as section Z. This is the last model; whatever it gives is what the paper reports, and
if it falls below 0.2120 the paper says the honest out-of-fold macro does not beat Evo 2 40B and
reports the per-type result instead.

## AB. Result of section AA (2026-11-30, 21:05)

`scripts/hier_leaderboard.py --split all` (log `logs/scc/hier_leaderboard_all.log`):
out-of-fold macro **0.2444** — Ribozyme 0.2452 (26 assays), tRNA 0.4725 (3), Aptamer 0.0155 (2);
count-controlled 0.1573. Above the best published model (Evo 2 40B, 0.2120) by +0.0324.

Status and limits, stated with the number:
- **Exploratory, not confirmatory.** The held-out assays' component scores were already seen when
  this amendment was written, so this is not a pre-registered test. What it does establish, and
  Amendment 4 S's 0.2650 does not, is that no assay was predicted by a model fitted or selected
  with its own family present.
- **The margin has no confidence interval.** RNAGym publishes only type means for the leaderboard
  models, not per-assay values, so no paired test against Evo 2 40B is possible from what we hold.
  Against the comparators we do hold per assay, the family-group cluster bootstrap gives
  +0.054 [−0.106, +0.191] vs Evo 2 7B and +0.051 [−0.023, +0.122] vs RNA-ERNIE: **both include 0**,
  while the paired per-assay Wilcoxon gives p = 0.0006 and p = 0.0039. With 15 family groups the
  cluster bootstrap is wide, and by Amendment 2 H-bis it is the interval we interpret. So the
  honest claim is a point estimate above the published best whose margin is not resolved at 95%
  by the clustered interval.
- The two-assay Aptamer type remains the weakness (0.0155 vs 0.0970). Each aptamer is its own
  family group, so out-of-fold there means predicting a protein-binding aptamer having never seen
  one; this is reported as a limitation rather than tuned.

## AC. An interval for the macro (2026-11-30, 21:30)

A paired test against Evo 2 40B is impossible: RNAGym publishes only type means for leaderboard
models, the per-variant predictions at marks.hms.harvard.edu are unreachable (connection fails, not
a 404; the same host was already unreachable on 2026-10-25, log §4), the GitHub repo ships only the
scoring scripts, and the Hugging Face dataset ships only assays. `scripts/macro_ci.py` therefore
puts a cluster-bootstrap interval on our own macro and asks where the published constant falls.
20000 resamples, seed 562. Two clusterings, both reported:

- **groups pooled** (as everywhere else in this project): macro 0.2444, 95% CI [0.0437, 0.3691].
- **groups within type** (the correct one for a statistic that averages type means, since a pooled
  resample can omit the single tRNA group and silently turn the macro into a two-type average):
  macro 0.2444, 95% CI **[0.1727, 0.3108]**.

Under either clustering **0.2120 lies inside the interval** — 74.5% of stratified resamples exceed
it. **The macro comparison is therefore not resolved at 95%, and the paper will say so.** The
ribozyme comparison is resolved: 26 assays, 12 groups, 0.2452, 95% CI [0.1423, 0.3156], with 99.3%
of resamples above the published 0.1081.

This interval treats the published value as fixed and ignores the pairing, so it is conservative in
one direction and anticonservative in another; it is reported as "our interval relative to a
published constant", never as a p-value for a difference.

**Consequence for the headline.** The defensible claim is the ribozyme one: on 26 of the 31 assays,
the category every language model handles worst, an out-of-fold probabilistic model more than
doubles the best published score with the interval clear of it. The macro number is reported as a
point estimate above the published best whose interval spans it, and the reason is named: two
aptamer assays in two family groups carry a third of the metric.

## AD. Conditioning the weights on available evidence: tested on development, rejected (2026-11-30, 21:50)

**Rationale, stated before running.** In the Amendment 6 AA fit a missing expert contributes its
prior mean of zero, but the relative weights of the experts that remain were estimated on a mixture
of two regression problems: 18 assays where the Rfam covariance model is present and carries the
largest weight, absorbing signal the others would otherwise explain, and 13 where it is absent
(both aptamers and three of the worst ribozymes). Standard missing-data practice is to condition the
weights on the observed evidence set, so deviations indexed by availability pattern (cm / no_cm)
were added, with their own prior width chosen out of fold alongside lambda.
`scripts/hier_leaderboard.py --pattern-blocks`; the Gram assembly for the extra blocks is checked
against a dense reference fit in `tests/test_hier_leaderboard.py`, and the option-off path is
checked to reproduce the AA fit exactly, so the registered 0.2444 stays reproducible.

**Development outcome:** out-of-fold macro **0.2820** against AA's **0.2853** (Ribozyme 0.1943 vs
0.1982, tRNA 0.4644 vs 0.4705, Aptamer 0.1874 unchanged). The extra flexibility costs slightly more
than it buys.

**Decision: rejected on development, and not run on the 31 assays.** By PROJECT.md working rule 1 the
development assays are where design choices are made, so a refinement that does not help there is
not carried forward, whatever it might have scored on the full benchmark. The primary model remains
the AA fit (macro 0.2444). This is recorded because the reasoning was sound and the negative result
is part of the evidence, not because the number is useful.

## AE. Choosing the global prior width out of fold: tested on development, rejected (2026-11-30, 22:05)

`tau`, the prior width on the global expert weights, was inherited as the constant 1.0 from
`scripts/combine_experts.py` while `lambda` is chosen out of fold. No hyperparameter should be fixed
by inheritance, so `--tune-tau` adds tau in {0.3, 1.0, 3.0} to the same inner
leave-one-family-group-out selection. **Development out-of-fold macro 0.2834 against 0.2853 with
tau = 1 fixed; count-controlled 0.1484 against 0.1542. Rejected on development**, like AD, and not
run on the 31 assays. The inner loop prefers tau = 0.3 in 9 of 10 folds, i.e. it would shrink the
global weights harder than is best out of fold — the inner objective is estimated from 10 family
groups and this is the overfitting of hyperparameter selection that Amendment 6 was written to
avoid in the first place, appearing one level down.

**Both AD and AE were rejected on the development set. The primary model is unchanged: Amendment
6 AA, out-of-fold macro 0.2444, interval [0.1727, 0.3108].**

## AF. The assay set matches the leaderboard's exactly (verified 2026-11-30, 22:00)

`data/raw/rnagym/fitness_prediction/reference_sheet_final.parquet` lists 70 assays: 26 Ribozyme,
3 tRNA, 2 Aptamer, 37 mRNA-coding, 2 mRNA-splicing. Our 31 scored assays are **exactly** the 31 in
the three ncRNA categories — no assay in those categories is unscored by us, and we score nothing
outside them. The macro is therefore computed over the same assays as the published leaderboard
value, which is what makes the comparison legitimate. It also confirms that the Aptamer category
genuinely contains two assays: the instability of the macro documented in AC is a property of the
benchmark, not of our assay selection.

---

# Amendment 7 (2026-11-30, 22:45): the few-shot adaptation setting

PROJECT.md working rule 2 declares two evaluation settings that are never mixed. Only zero-shot
transfer has been run. This registers the second one, **before any few-shot number exists**.

## AG. Protocol

For every assay, a **pre-declared random 10% of its variants** (numpy default_rng, seed 562, drawn
once per assay) is the adaptation set; the remaining **90% is the evaluation set**, and every model
in this setting — adapted or not — is scored on that same 90%. Numbers from this setting are never
compared with the zero-shot numbers of Amendments 1–6 or with the published leaderboard, which is
zero-shot.

**An identifiability point that shapes the design.** Spearman is invariant to any monotone
transformation of the prediction, so fitting a per-assay readout h_a on the adaptation set cannot
change the metric at all. Few-shot gain in this setting can therefore come only from **reweighting
the experts**, which is what is tested.

## AH. The model: a per-assay posterior over expert weights

The hierarchy of Amendment 6 AA gains one more level. For assay a in family group g:

    w_a ~ N(mu_g, nu^2 I),      y_z,ai = sum_k w_ak x_ai,k + noise

where **mu_g is the out-of-fold global weight vector** — fitted by the AA procedure on the family
groups other than g, so it has never seen assay a's family — and the adaptation set supplies the
likelihood. The MAP is closed-form from the same per-assay Gram matrices,

    w_a = (G_a + I/nu^2)^{-1} (b_a + mu_g/nu^2),

so nu = 0 recovers the zero-shot model exactly and nu -> infinity is an unregularised per-assay
fit on 10% of the data. y is rank-inverse-normal transformed **within the adaptation set only**, so
the fit sees nothing about the evaluation set's distribution.

**nu is chosen out of fold**, never per assay: for each held-out family group, nu is taken from
{0.003, 0.01, 0.03, 0.1, 0.3, 1.0} by the value maximising the macro over the other groups'
assays, each adapted on its own 10% and scored on its own 90%.

## AI. Tests, all on the 90% evaluation sets

1. **Primary (the switch-off):** adapted weights minus zero-shot weights `mu_g`, as a macro and as
   a ribozyme mean, with the family-group cluster bootstrap and the paired Wilcoxon. Passes if the
   cluster CI excludes 0 — i.e. 10% of an assay's labels demonstrably buy something.
2. Adapted weights minus each single expert on the same 90%.
3. Reported whatever it shows: the per-assay weights on the five failing assays of log §19. If the
   adapted weight on `bhatt` goes negative on `Janzen_2022_fam31`, where the folding score is
   anti-correlated with fitness, that is the mechanism of any gain and is stated as such.

## AJ. Status

Post-hoc with respect to Amendments 1–6 (every zero-shot held-out result had been seen), so it is
**not** a confirmatory test of the project's hypothesis, and it is labelled exploratory. It is a
pre-registered protocol for a setting in which no number has yet been computed, run once over
development and once over all 31 assays. It cannot and will not be used to revise any zero-shot
claim.

---

# Amendment 8 (2026-11-30, 22:05): the out-of-scope negative control

PROJECT.md's scope note says splicing, translation and coding assays are "reported separately as
out-of-scope controls, because the hypothesis does not predict them". That has never been computed.
It is a falsification test: if the pre-registered primary score `bhatt` ranked mutations as well on
protein-coding assays — where fitness is set by the protein, not by an RNA fold — its success on
ribozymes would not be evidence for the ensemble mechanism.

## AK. Eligibility and score, fixed before computing

Every RNAGym assay outside the three ncRNA categories whose construct is **<= 425 nt**, the length
of the longest in-scope assay (`Soo_2021_ribozyme`), so folding cost and numerical reliability match
what the project already does. That is 17 of the 39 out-of-scope assays: 2 mRNA-splicing and 15
mRNA-coding. No other filter. Score: `bhatt` (PREREG Amendment 1 F), which is reference-free and so
computable without a functional structure, with `overlap` and the stability baseline `S1` alongside.
Signed Spearman per assay, as everywhere else. `scripts/out_of_scope_control.py`.

## AL. What each group predicts, stated in advance

- **mRNA-coding (15 assays, the actual control).** Mostly Tsuboyama 2023, where RNAGym encodes each
  variant as a nucleotide sequence and many substitutions are **synonymous** while the measured
  quantity is protein stability. A folding score is therefore asked to rank sequences whose protein
  is identical. **Prediction: bhatt near zero.** If instead |rho| is comparable to the in-scope
  ribozyme mean of 0.172, the ensemble interpretation of our main result is undermined and the
  paper must say so.
- **mRNA-splicing (2 assays).** Not a negative control on reflection, and this is recorded before
  the numbers are interpreted: splicing depends on the accessibility of splice sites, which is an
  RNA secondary-structure property, so the hypothesis arguably does extend here. Measured first at
  22:00 on the two eligible assays: `bhatt` +0.165 (Ke_2017) and +0.163 (Julien_2016), against the
  in-scope ribozyme mean of 0.172. Reported as a positive finding in a third domain, not as a
  control, and flagged as post-hoc in its interpretation.

The split between these two groups was decided by RNAGym's own `rna_type` labels, not by us, and
the coding prediction above was written before any coding assay was scored.

---

# Amendment 9 (2026-11-30, 22:10): Approach 3's independent probing check

APPROACHES.md states Approach 3's support condition as "learned theta improves held-out-family
prediction **and** agreement with independent probing data". The first half failed decisively
(log 15.4). The second half is registered here. It distinguishes two readings of that failure:

- theta also agrees better with probing -> the corrections are a real improvement to the *structural*
  model, and structure accuracy is not what limits fitness ranking. The bottleneck is the map from
  ensemble to function.
- theta agrees worse with probing too -> the corrections fit mutational-scan idiosyncrasies, and the
  honest description of Approach 3 is overfitting.

## AM. Protocol

Data: RNAGym's `secondary_structure_prediction` test split (RMDB/Ribonanza), which shares no
sequence and no measurement type with the fitness assays. Filters fixed here: SNR >= 2.0, construct
<= 200 nt, modifier in {DMS, 2A3}; 3000 sequences sampled with seed 562. Reactivity is high where a
nucleotide is unpaired, so the comparison is Spearman between measured reactivity and the model's
**P(nucleotide unpaired)** — a posterior marginal of the Boltzmann ensemble from base-pair
probabilities. DMS reacts mainly at unpaired A and C, so DMS sequences are scored at A/C positions
only; 2A3 at all four. gamma plays no part: probing constrains the ensemble, not the functional
state. Paired per sequence (both models see identical data); Wilcoxon plus a bootstrap CI over
sequences. Primary: mean of (learned − Turner), with the CI.

## AN. Disclosure and prediction

**An 80-sequence pilot was run at 22:05, before this text, to debug the reactivity parser** (the
field is not valid JSON). It gave learned − Turner = **+0.0262 [+0.0040, +0.0488]**, driven by 2A3
(+0.063, 79% of sequences) with DMS flat (+0.0006). So this amendment is written with a pilot
result already seen, and the full 3000-sequence run is a larger, independently drawn sample rather
than a blind test. Stated plainly rather than presented as a prediction.

The pilot's split between chemicals is mechanistically coherent, which is why it is worth the full
run: the learned corrections act mostly on G/U pairing (CG stronger by 0.76, GU weaker by 0.50
kcal/mol per pair, Amendment 5 T), and DMS cannot see those positions because it probes only A and
C. If the full run holds, Approach 3's conclusion becomes "the learned energetics are better physics
that does not help the task", which is a stronger and more useful negative result than
"the corrections overfit".

---

# Amendment 10 (2026-12-02, 19:4x): the benchmark moved to v0.2 — both aggregations are reported

**Written and committed before computing any v0.2 number for our model.** The choice below was made
by Ege on 2026-12-02 after being shown only the *published* v0.2 tables and the structural change in
protocol, never our own score under it. That ordering is the point of this amendment: the protocol is
fixed before its outcome is known.

## AO. What changed upstream

RNAGym published a v0.2 fitness leaderboard (snapshot in `data/raw/rnagym_v02/`, fetched
2026-12-02 from branch `v0.2`). Three changes affect us:

1. **29 ncRNA assays, not 31.** `Beck_2022_ribozyme` and `Kobori_2016_osa_ribozyme` are gone.
   Ribozyme 24, tRNA 3, Aptamer 2.
2. **Assays of the same molecule are averaged first**, ProteinGym-style, before the category mean:
   `Zhang_2024_line1_mini_ribozyme` with `Zhang_2024_line1_full_ribozyme` (molecule
   `LINE1_TS_like_ribozyme`), and `Domingo_2018_tRNA` with `Li_2016_tRNA` (molecule
   `tRNA_Arg_CCU_yeast`). So the macro averages **27 molecules**: Ribozyme 23, tRNA 2, Aptamer 2.
3. **New top entries, and new simple baselines.** Full precision in
   `data/raw/rnagym_v02/leaderboard_signed_3ncRNA.csv`:

   | model | Ribozyme | tRNA | Aptamer | macro |
   |---|---|---|---|---|
   | EVmutation* | 0.3228 | 0.4502 | 0.1371 | **0.3034** |
   | RNA-2Di | 0.2496 | 0.4677 | −0.0677 | 0.2165 |
   | AIDO.RNA (650M) | 0.0610 | 0.4782 | 0.0934 | 0.2109 |
   | evo2_40b | 0.1012 | 0.4176 | 0.0970 | 0.2053 |
   | mutation_count | — | — | — | 0.18 (README) |

   \* EVmutation scores 22 of 29 assays and 490,522/825,011 variants (59.5%), and its row is
   computed on those variants only (`evmutation_coverage.csv`). This is the same coverage-induced
   selection bias documented in log §16 and guarded against in `scripts/leaderboard.py` by the
   full-coverage admissibility filter; it must be reported next to the number, not silently.

Two upstream facts are recorded here because they bear on our framing, not on our numbers.
**PROJECT.md's premise that the benchmark contains no alignment-based fitness model is now false** —
EVmutation, a pairwise/Potts model on Riboseek MSAs, ranks first. The premise that it contains no
thermodynamic-ensemble model still holds: RNA-2Di is a dinucleotide substitution log-odds score, not
a folding model. And v0.2 added **per-mutation-count tables** "so the number of mutations alone ranks
nothing", which is independently the count-controlled co-primary this project has carried since
Amendment 1 F.

## AP. What we will report: both aggregations, and the within-count form

No model is refitted and no variant is rescored. The frozen out-of-fold per-assay predictions of
Amendment 6 AA are reused exactly; **only the aggregation changes.** All three of the following are
reported in the paper regardless of which is more favourable to us:

1. **v0.1.1 aggregation (as pre-registered, already in log §17):** 31 assays, mean of assays within
   RNA type, mean of the three type means. Comparator `evo2_40b` = 0.2120.
2. **v0.2 aggregation:** restrict to the 29 assays of
   `data/raw/rnagym_v02/reference_sheet_final.csv`, average assays sharing a `MOLECULE_ID`, average
   molecules within category, then average the three categories. Comparators as the table above,
   with EVmutation's coverage caveat attached.
3. **Within-mutation-count, in their exact form:** Spearman among variants with the same number of
   mutations within each assay, for counts with at least 30 variants and non-constant fitness;
   molecules averaged first; counts never averaged together. Compared against
   `leaderboard_by_mutation_count.csv`. This is reported *in addition to* our own count-controlled
   partial Spearman, not as a replacement, since the two are different statistics.

Each macro carries a cluster bootstrap 95% CI over family groups, stratified within type, exactly as
Amendment 2 H-bis specifies. Reporting both aggregations removes the choice: there is nothing to
select, and a reader can check either against the published tables.

## AQ. What would count against us

If our v0.2 macro falls below RNA-2Di's 0.2165 or AIDO.RNA-650M's 0.2109 — the best models that
score every assay — then the point-estimate claim of leading the full-coverage field does not
survive the protocol change, and the paper says so in those words. EVmutation's 0.3034 is above our
v0.1.1 figure already; the honest comparison against it is on the variants it covers, which is
exactly what `leaderboard_evmutation.csv` provides, and our own number on that subset is **not**
computed for this amendment because the subset is defined by another model's alignment coverage and
scoring it would reward the same bias we filter out of our own selection.

---

# Amendment 11 (2026-12-03): two readout refinements, both on development only

Written and committed **before either model was implemented or run.** Both borrow a move from the
deep-generative-model literature (Lopez et al. 2018, scVI) without borrowing its neural network,
which the course rules forbid: scVI's contribution was a generative model of the *measurement
process* plus amortization of per-batch parameters into a shared function, and those two ideas are
separable from the encoder that implements them.

**Why a monotone link is not on the list.** Spearman is invariant to monotone transformations, so a
saturating or censored link from ensemble to fitness cannot change the primary metric by
construction. Only changes that alter the **ranking** can, which means changing the fitted weights
or the per-variant information used to fit them. Both proposals below do that; a link function
would not, and is therefore not tested.

## AR. Option 2, amortized covariate gate on the folding expert

Amendment 6 AD already conditioned the weights on which experts an assay has, by splitting all eight
weights into two free blocks, and it **lost on development** (0.2820 against 0.2853). The diagnosis
is variance, not direction: it spent eight extra parameters across 15 family groups. This amendment
tests the parsimonious form of the same idea — one shared scalar instead of a free block:

    w_{a,bhatt} = mu_bhatt + beta * z_a ,    beta ~ N(0, 1)

with `z_a` a **standardized, label-free assay covariate**, computed from the registry and never from
fitness. Exactly one extra parameter for the whole model. `beta = 0` recovers Amendment 6 AA
exactly, which is the nested switch-off the course requires.

Two candidate covariates are declared here, and **the choice between them is made out of fold** in
the same inner leave-one-family-group-out loop that already selects lambda, never by looking at the
development macro of each:

- `z_a = log(1 + alignment_depth)`, standardized across assays;
- `z_a = has_rfam`, standardized (effectively a centred indicator).

**Motivation, stated before the test.** All five assays the current model fails have
`alignment_depth = 0` and no Rfam family, and `has_rfam` has Spearman +0.468 with our per-assay rho
across the 31. That correlation was computed on all 31 assays and is therefore **already informed by
the benchmark set**; it is a motivation, not evidence, and the test below is what counts.

## AS. Option 1, Student-t measurement model

The fitness readouts are heavily quantized: `Zhang_2020_cpeb3` reports 111,417 variants on 156
distinct values, `Zhang_2024_line1_mini` 149,710 on 474, and 8 of 31 assays are over 50% tied,
holding 62% of all variants. The score is a ratio of small integer read counts, so per-variant
precision varies by orders of magnitude, and the current Gaussian likelihood ignores that entirely.
The faithful count model is not identifiable here, because RNAGym publishes `dms_score` only and
never the underlying counts. The identifiable form is a Gaussian scale mixture:

    y_ai | u_ai ~ N(x_ai' w_a, sigma^2 / u_ai),   u_ai ~ Gamma(nu/2, nu/2)

which marginalizes to a Student-t with `nu` degrees of freedom and is fitted by EM: the E step sets
`u_ai = (nu + 1) / (nu + r_ai^2 / sigma^2)` and the M step is the existing weighted ridge solve with
those weights folded into the per-assay Gram matrices. Low-precision variants are down-weighted, the
fitted weights move, and the zero-shot ranking changes. `nu -> infinity` recovers the Gaussian model
exactly, giving the nested switch-off. `nu` is selected **out of fold** over
`[2, 4, 8, 16, 32, inf]`, never per assay.

## AT. Decision rule, fixed now

Both are evaluated on the **21 development assays only**, with the identical nested
leave-one-family-group-out protocol of Amendment 6 AA, and compared against that model's development
macro of **0.2853** (count-controlled 0.1542).

- A refinement is **accepted** only if it raises the development macro, and it is then run once
  against the 31-assay and 29-assay aggregations and reported with the same cluster intervals.
- A refinement that does not raise the development macro is **declined and logged**, exactly as the
  four refinements of Amendment 6 AD/AE and the Potts and unsupervised-factor-analysis variants
  were, and it is **not** run against the benchmark set.
- Neither refinement is run on the held-out assays, which were already spent under Amendments 3-5.
- If both are accepted, they are reported separately and also in combination, and the combination is
  likewise selected out of fold.

No tolerance is applied: a difference below 0.01 is reported as what it is, a difference that the
development set cannot resolve, and the simpler model is kept.

---

# Amendment 12 (2026-12-03): a zero-shot latent-mechanism model (MechMix-ZS)

Written and committed **before the model was implemented or run.** Amendments 11 AR and AS both
failed, and §24/§25 record why. This amendment is the last modelling attempt; whatever it returns,
the model is frozen afterwards.

Approach 4 (`src/foldfit/models/mechmix.py`) is already a latent-variable generative model fitted by
variational EM, and on development it beats its own switch-offs on held-out log predictive density
for 13 of 18 assays. It has never contributed to any ranking, because it is used for mechanism
attribution only. Two properties block it, and this amendment removes both.

## AU. The two blockers, and why each is removable

**Blocker 1: `z_p` is a free parameter per position, so it needs the target assay's own labels.**
Removed by amortizing it onto position-level covariates that are computable without any fitness
data, exactly as `scVI` (Lopez et al. 2018) replaces per-cell variational parameters with a shared
function — here a logistic model rather than a neural network, which the course rules forbid and
which 31 assays could not support anyway:

    logit q_p = w' f_p

    f_p = [ paired in the reference fold, stem vs loop, nucleotide identity (3 dummies),
            normalized distance to the nearest helix end, normalized position along the construct,
            conservation where an alignment exists (0 and flagged where it does not) ]

`w` is shared across assays and fitted on training families only, so an unseen family is scored with
no labels. Reference structures exist for all 31 assays, so every feature but conservation is free.

**Blocker 2: the likelihood needs `E[h(φ)]` with `h` a sigmoid, which forces an exact sum over
2^k configurations and restricts the model to k ≤ 2 substitutions — only 29.7% of the variants.**
Removed by the same invariance that rules out link-function tinkering elsewhere: `h` is monotone in
φ, and **Spearman is invariant to monotone transformations**, so `h` cannot affect the metric and is
dropped for ranking. What remains is linear in the latent indicators, and the mean-field expectation
is then exact for **any** mutation count, with no enumeration:

    y_ai = beta0 + beta1 * S_ai + beta2 * sum_{p in M_ai} z_p + noise,   z_p ~ Bernoulli(q_p)

    E_q[(y - beta0 - beta1 S - beta2 sum z)^2]
        = (y - beta0 - beta1 S - beta2 sum_p q_p)^2 + beta2^2 * sum_p q_p (1 - q_p)

The second term is the variance of a sum of independent Bernoullis and is what makes the bound
exact rather than approximate. Inference maximizes the resulting ELBO (Gaussian expected
log-likelihood minus `sum_p KL(Bern(q_p) || Bern(pi))`) over `(beta, sigma^2, w, pi)`: `beta` and
`sigma^2` in closed form given `q`, and `w` by L-BFGS. `S_ai` is `bhatt`, the pre-registered primary.

**The ranking score is** `beta1 * S_ai + beta2 * sum_{p in M_ai} q_p` — the ensemble score, adjusted
by how much of the variant's mutational load falls on positions the model expects to matter beyond
the ensemble. This is the project's hypothesis stated as a predictor.

## AV. The switch-offs, which decide whether the novel part earns its place

Two nested restrictions, both reported whatever they show:

1. **`beta2 = 0`** recovers the pure ensemble score `bhatt`. This asks whether the latent mechanism
   term adds anything at all.
2. **`w = 0`, so `q_p` is a constant `pi` for every position.** Then
   `beta2 * sum_p q_p = beta2 * pi * k_a`, which is **a mutation-count baseline**: the model reduces
   to the ensemble score plus a multiple of the number of substitutions. This is the switch-off that
   matters, because mutation count alone already scores 0.18 on the published leaderboard. If
   MechMix-ZS does not beat this restriction, then its position features carry nothing and it is
   counting mutations with extra steps. That must be stated in those words if it happens.

## AW. Evaluation and the decision rule, fixed now

Development assays only, nested leave-one-family-group-out, identical to Amendment 6 AA. Any
hyperparameter is chosen in the inner loop, never on the development macro.

- Reported standalone against `bhatt` and against both switch-offs of AV, for interpretation.
- **Accepted** only if adding it as a ninth expert to the Amendment 6 AA pool raises the development
  macro above **0.2853**. Then, and only then, it is run once against the 31-assay and 29-assay
  aggregations with the usual cluster intervals.
- **Declined and logged** otherwise, like the six refinements before it, and not run against the
  benchmark set.
- Not run on held-out assays, which were spent under Amendments 3-5.
- No tolerance: a difference under 0.01 is reported as unresolved and the simpler model is kept.

**This is the final modelling amendment.** Whatever it returns, no further model variants are
proposed against this benchmark; the remaining work is the write-up.

---

# Amendment 13 (2026-12-04): few-shot model class, and a labelled comparator

**This amendment breaks the "final modelling amendment" declaration of Amendment 12, and that is
recorded rather than hidden.** Ege asked for two specific things after §30; both are in the
few-shot setting, which Amendment 12's sentence did not contemplate, and neither touches the
zero-shot benchmark result. The deviation is logged here so the sequence of commitments stays
auditable.

## AX. What is tested

Both are evaluated on the **development assays only**, on a single internally consistent set of
10%/90% splits computed inside one script, so every model below is scored on identical evaluation
variants. Nothing is compared across scripts, because a split computed from a different row
filtering would not be the same split.

1. **MechMix-ZS fitted per assay (the richer model class with labels).** Amendment 12 amortized the
   latent indicator onto position covariates precisely because zero-shot forbids target labels. In
   few-shot that constraint is gone, so `q_p` can be fitted **for the target assay itself** — the
   original Approach 4 idea, now usable at any mutation count because §26 dropped the monotone
   readout. Parameters `(w_a, b_a)` are fitted on the 10% adaptation set of each assay and the
   remaining 90% is scored.
2. **Evo 2 + mutation count, fitted per assay (the labelled comparator).** A single score cannot
   benefit from few-shot labels, because the only thing fittable to one score is a monotone
   transform and Spearman is invariant to it. Two features can. This gives the strongest published
   model the same advantage our method has, so that the few-shot claim is not "they could not use
   labels" but "they could, and here is the result".

## AY. Reference models, scored on the same splits

`bhatt` alone; `lm_evo2` alone; the eight-expert pool ridge-fitted per assay on the same 10%, which
is the Amendment 7 procedure in its weakly-regularized limit.

## AZ. Decision rule

- The comparator is a **baseline**: it is reported whatever it shows, and it can only weaken or
  confirm the few-shot claim. No accept or decline attaches to it.
- **MechMix-ZS few-shot is accepted** only if it raises the development few-shot macro above the
  eight-expert per-assay fit computed in the same script. Declined and logged otherwise.
- Neither is run against the 31-assay benchmark without a separate explicit approval, and neither
  touches the held-out assays.
- No tolerance: a gap under 0.01 is reported as unresolved and the simpler model is kept.

---

# Amendment 14 (2026-12-04): ensemble-coupled epistasis (Approach 2, finally built)

Written and committed before implementation. Amendment 12 declared itself final and Amendment 13
already recorded one deviation; this is the second, and it is logged for the same reason.

## BA. Why

Every score in the pool is additive over positions, and **99.4% of benchmark variants carry two or
more substitutions**. The models ahead of us are precisely the ones with a pairwise term:
EVmutation is a Potts model whose couplings are fitted to an MSA, and RNA-2Di sums dinucleotide
substitution odds. EVmutation's couplings require homologs, which is why it scores none of the six
assays with no alignment and goes negative past four substitutions (§23.3).

The Boltzmann ensemble supplies a coupling matrix that needs no homologs at all: the base-pair
probability matrix `P_ij` of the wild type. This amendment tests whether physics-derived couplings
recover the epistasis signal that evolutionary couplings provide.

## BB. The two features, defined before computing

For wild type `w` with pair probabilities `P_ij` (ViennaRNA, same ensemble as every other score),
and a variant mutated at position set `M`:

    break_a  = sum over (i,j) with i in M or j in M of  P_ij * 1[ (w_i,w_j) canonical
                                                                 and (v_i,v_j) not canonical ]
    comp_a   = sum over (i,j) with i in M and j in M of P_ij * 1[ (v_i,v_j) canonical
                                                                 and exactly one single mutation
                                                                 would have broken it ]

`break` is first-order: how much pairing mass the mutation destroys, weighted by the ensemble's
confidence in each pair. `comp` is **second-order and is the novel term**: it fires only when two
mutated positions pair with each other and jointly preserve the pair, which is a compensatory
double mutant. Canonical means AU, UA, GC, CG, GU, UG. Both are computed from the wild-type
ensemble only and use no fitness data.

## BC. Switch-offs and decision rule

- **`comp` alone is the claim.** `break` is largely a restatement of what `bhatt` already measures,
  so the nested switch-off is the pool **with `break` but without `comp`**. If adding `comp` does
  not improve on that, the epistasis term carries nothing and this is reported as a negative result.
- Evaluated on the **21 development assays only**, nested leave-one-family-group-out, against the
  Amendment 6 AA development macro of **0.2853**, exactly as Amendments 11 and 12.
- Accepted only if the full pool beats both 0.2853 and the `break`-only variant. Declined and
  logged otherwise, and not run against the benchmark without separate approval.
- No tolerance: under 0.01 is unresolved and the simpler model is kept.

---

# Amendment 15 (2026-12-05): the one-bit hypothesis — a label-light setting

Written and committed before implementation.

## CA. The hypothesis

§29 established that the assays our zero-shot model fails are not assays where the folding ensemble
is uninformative, but assays where it is **inverted**: `Janzen_2022_fam31` has `bhatt` at −0.411,
more than twice the ribozyme mean in magnitude and pointing the wrong way. §30's oracle ladder
quantified what that costs: an oracle supplying only the **sign** of our own prediction on each
assay is worth **+0.0524** macro, four times the gain of any of the nine pre-registered modelling
refinements, and more than half of the entire zero-shot-to-few-shot gap.

If the binding constraint really is one bit per assay, then the standard few-shot protocol — 10% of
an assay, often thousands of measurements — is a very expensive way to buy it. **The hypothesis is
that a handful of measurements recovers most of that +0.0524**, because estimating the sign of a
correlation is a far easier statistical problem than fitting per-assay weights.

This defines a third evaluation setting, between the two the project guide fixes:

- **zero-shot**: no target-assay labels.
- **label-light (new)**: `n` randomly chosen measured variants from the target assay, used *only*
  to choose a sign in {−1, +1}; the model itself is never refitted.
- **few-shot**: a pre-declared 10%, used to refit per-assay weights.

## CB. The procedure, fixed now

For each assay and each budget `n` in **{5, 10, 20, 50, 100, 200}**:

1. Draw `n` measured variants uniformly at random, seeded, **20 replicate draws** per (assay, n).
2. Compute `s = sign(Spearman(prediction, fitness))` on those `n` variants only.
3. Apply `s` to the frozen zero-shot prediction and score Spearman on **the variants not drawn**,
   so the probe set is never also the evaluation set.
4. Macro as everywhere else: mean within RNA type, mean of the three type means. Average over
   replicates.

The prediction is the frozen out-of-fold eight-expert model of Amendment 6 AA. **Nothing is
refitted at any budget** — the only thing bought with labels is one bit.

## CC. Reference points, all computed on the same evaluation variants

- `n = 0`, no flip: the zero-shot model.
- the **sign oracle**: the flip chosen with full knowledge, the +0.2968 of §30 — the ceiling.
- the **10% few-shot** model of Amendment 7, which refits weights — the comparison that says
  whether weights buy anything beyond the sign.

## CD. What would count as the result, and what would refute it

- **Supports the hypothesis** if the macro at `n = 20` recovers **at least half** of the gap between
  no-flip and the sign oracle, and if the curve is clearly flat by `n = 100`.
- **Refutes it** if even `n = 200` recovers less than half, which would mean the sign is hard to
  estimate and the few-shot gain is mostly about weights rather than direction.
- Reported either way, and reported with the per-budget spread across the 20 replicate draws, not
  only the mean, because a protocol that works on average but fails on a quarter of draws is not a
  usable protocol.

This is run on **all 31 assays** at once rather than development first: it refits nothing, selects
nothing, and has no hyperparameter, so there is no quantity that could be tuned on the benchmark.
The frozen predictions it reads were produced under Amendment 6 AA and are unchanged.

---

# Amendment 16 (2026-12-05): a confidence-gated sign, before seeing whether it helps

Written and committed after seeing the bare-sign result of Amendment 15 and **before** computing
anything about the gated rule.

## CE. Why

Amendment 15's criterion failed: a bare sign estimated from 20 draws recovers 16% of the oracle
gap, not the registered 50%, and at 5 or 10 draws flipping is **worse than not flipping**
(−158% and −70%). The reason is an asymmetry the bare rule ignores. A correct flip gains roughly
`2|rho|` on that assay and an incorrect one loses the same, so at small `n`, where the sign estimate
is wrong 25–28% of the time, the expected value is negative.

The fix is a decision rule rather than a better estimator: **flip only when the evidence for a
negative correlation is strong**, and otherwise keep the zero-shot prediction unchanged. That is
the Bayes action under the loss above, and it costs nothing when the data are uninformative.

## CF. The rule, fixed now

With `r` the Spearman correlation on the `n` probe variants, use the Fisher transform
`z = atanh(r) * sqrt(n - 3)`, which is approximately standard normal under rho = 0, and flip iff

    P(rho < 0 | probe)  >  0.9        i.e.   z < -1.2816

A single fixed threshold, chosen as the conventional 90% posterior under a flat prior on `z`, not
tuned and not selected per assay or per budget. `n < 5` is never flipped because the transform is
undefined.

## CG. What counts

- **Supports** the gated rule if it is **monotone and never worse than not flipping** at every
  budget, and reaches at least the bare rule's recovery at `n >= 100`.
- **Refutes** it if it is still worse than no flip at any budget, which would mean the sign is not
  reliably estimable at any affordable cost and the whole label-light setting should be dropped.
- The worst replicate draw at each budget is reported alongside the mean, as in Amendment 15 CD.

Nothing is refitted; the frozen Amendment 6 AA predictions are unchanged. The bare-sign results of
Amendment 15 are reported in full regardless of how the gated rule performs.

---

# Amendment 17 (2026-12-05): a budget-dependent threshold, chosen out of fold

Written before implementation. Amendment 16's fixed 90% threshold is too timid at large budgets
(78% of the gap at n = 200 against the bare rule's 98%) and still slightly harmful at n = 5. The
obvious repair is to let the threshold depend on the budget. Choosing it on the same assays it is
scored on would be exactly the tuning this project forbids, so:

## CH. Protocol

For each budget `n` independently, the threshold `z*` is selected by **nested
leave-one-family-group-out over the 15 RNA family groups**, the same scheme used for every
hyperparameter since Amendment 6 AA: for held-out group `g`, pick the `z*` maximizing the macro on
the other 14 groups, then apply it to `g`. Grid:

    z* in {-2.33, -1.96, -1.64, -1.28, -0.84, -0.52, 0.00}

`z* = 0` is the bare sign rule of Amendment 15 and `z* = -1.28` is the fixed gate of Amendment 16,
so both earlier rules are nested inside the grid and the comparison is a true switch-off.

## CI. What counts

- **Supports** the budget-dependent rule if its out-of-fold macro is at least the better of the two
  fixed rules at every budget, and never worse than not flipping.
- **Refutes** it otherwise, in which case the honest conclusion is that no threshold rule beats
  simply using the bare sign once the budget is above about 50, and the practical advice reduces to
  a minimum budget.
- The selected `z*` per budget is reported, because a rule that selects a different threshold in
  every fold is not a rule anyone can reuse.

---

# Amendment 18 (2026-12-05): extending the site-recovery test to three more assays

Written and committed before any structure is parsed or any contact computed.

## CJ. Why

Aim 2's second half is the project's most biologically interesting result: MechMix's beyond-fold
labels, fitted with no site annotation, single out the seven glmS nucleotides within 4 A of the
GlcN6P ligand (held-out, one-sided Mann-Whitney **p = 0.0026, AUROC 0.81**, §14.4). It rests on one
assay. §37 established that the tRNA anticodon cannot extend it, because two of the three tRNA
libraries never mutate the anticodon at all.

Four ncRNA assays in the benchmark have a solved structure. One, `Andreasson_2020` (PDB 2Z75), is
the glmS test already reported. The other three have never been used:

| assay | PDB | split |
|---|---|---|
| `Guy_2014_tRNA` | 1EHZ (yeast tRNA-Phe) | development |
| `McRae_2024_5tu_ribozyme` | 8T2P | development |
| `McRae_2024_t1_ribozyme` | 8T2P | development |

All three are development assays with MechMix fits already computed, so **no held-out budget is
spent and no model is refitted.** Only the annotation is new.

## CK. The annotation, defined before computing it

A construct position is labelled a **tertiary-contact site** if, in the solved structure, its
residue has any heavy atom within **4.0 A** of a heavy atom of another residue that is

- **not** adjacent in sequence (|i - j| > 1), and
- **not** a partner in the reference secondary structure used by the model.

So the label captures contacts the secondary-structure model does not already represent, which is
exactly the class of effect the beyond-fold term is supposed to pick up. The 4.0 A cutoff and the
exclusions are fixed here and are the same cutoff used for the glmS ligand contacts.

PDB residues are mapped to construct positions by exact matching of the structure's resolved
sequence against the construct; any assay where the match is ambiguous or covers under 50% of the
construct is **dropped and reported as dropped**, not force-aligned.

## CL. The test and the decision rule

The same statistic as §14.4: one-sided Mann-Whitney of the beyond-fold posterior `q_site` at
tertiary-contact positions against all other observed positions, plus AUROC and the two medians,
per assay and pooled.

- **Supports** the generalisation if the pooled test is significant at 0.05 one-sided **and** at
  least two of the three assays point the same way individually.
- **Refutes** it otherwise, in which case the glmS result is reported as a single-assay finding
  that did not generalise to tertiary contacts, which is a weaker but honest claim.
- Reported per assay whatever happens, with the number of contact positions, because a test on
  three or four positions is not evidence and must be visible as such.

---

# Amendment 19 (2026-12-05): a selective tertiary annotation, after Amendment 18 proved vacuous

Amendment 18's test is **refuted and stays on the record** (§40). This amendment changes the
annotation for a reason that is a property of the annotation and not of the outcome, stated here
before anything is recomputed.

## CM. Why 18 was uninformative

Its label -- any heavy atom within 4.0 A of a non-adjacent, non-base-paired residue -- is nearly
vacuous on a compact RNA:

| assay | labelled tertiary | not labelled |
|---|---|---|
| `McRae_2024_5tu` | 136 | 15 |
| `McRae_2024_t1` | 120 | 15 |

A label carried by 90% of positions cannot discriminate anything, so the non-significant result is
uninformative rather than negative. The glmS test worked because ligand contacts are 7 of 64.

## CN. The replacement, fixed now

A position is a **tertiary site** if one of its **base** heavy atoms (ring and exocyclic atoms
only, excluding sugar and phosphate) lies within **3.5 A** of a **base** heavy atom of a residue
that is neither sequence-adjacent nor its partner in the reference secondary structure. This is the
conventional notion of an RNA tertiary interaction: base-base contacts outside the secondary
structure, rather than any proximity whatsoever.

**Interpretability gate, checked before the test is run and reported either way:** the annotation
must mark between **5% and 50%** of observed positions in an assay. An assay outside that band is
reported as uninformative and excluded from the pooled test, by the same logic that makes 18
uninformative. This is a property of the label, computable without touching `q_site`.

## CO. Mapping fix

`Guy_2014_tRNA` was dropped in 18 because 1EHZ is heavily modified and the parsed sequence did not
match the construct exactly. Matching is changed to allow mismatches at positions whose residue is
a modified base, which is a parsing fix rather than a change of test.

## CP. Decision rule

Unchanged from 18 CL: pooled one-sided Mann-Whitney at 0.05 with at least two assays agreeing
individually. Both this result and 18's are reported, with 18 labelled as the uninformative first
attempt and this as a second attempt made after seeing that its label was vacuous. **If this is
also non-significant, the conclusion is that the glmS finding did not generalise**, and it is
reported that way.

---

# Amendment 20 (2026-12-05): external replication of Aim 1 on assays outside RNAGym

Written and committed before any score is computed on these data.

## CQ. What and why

Every result so far lives on RNAGym. NABench (arXiv 2511.02888, `github.com/mrzzmrzz/NABench`)
releases 47 assay files, of which **14 are non-coding RNA assays absent from our 31**. They are the
first data in this project that the model has never been exposed to in any form.

Of the 14, only the nine **`Rachapun_2022_L*_R1_R2_ribozyme`** assays are usable:

- 35 nt, 1,984–11,960 variants each, ~40,800 variants in total, alphabet ACGU, one length per assay;
- a median of 2 substitutions from the stated wild type, range 0–3, and **the wild type is present
  in the library** — a conventional mutational scan.

The five `Townshend_2015_*nt_aptamer` assays are **excluded, and the exclusion is recorded here
before any of their numbers are seen**: their mutant strings are of the form `N13G,N14G,...`, a
randomized 50-nt window with 4–42 differences per variant and no wild type in the library. Every
score in this project is wild-type-relative, so it is undefined on a randomized library. Excluding
them costs the aptamer category, which is the one this project most needs, and that is stated as a
loss rather than a choice.

## CR. The test

Exactly the Aim 1 test of §12, unchanged, on the nine new assays:

- **Primary score** `bhatt`, the reference-free Bhattacharyya overlap between the variant's and the
  wild type's pairing-state marginals. These assays have no Rfam family, so the reference-dependent
  S2 and S3 are unavailable and are not computed.
- **Switch-offs**, the same two as §12: `S1` (ensemble free energy, stability only) and `S4` (ΔMFE).
- **Baseline**: mutation count, added because §34–§35 showed it is the comparison that matters.
- Signed Spearman per assay, mean over the nine, with a bootstrap 95% CI over assays, and the
  count-controlled partial Spearman alongside, as everywhere else.

## CS. Decision rule

- **Replicates Aim 1** if `bhatt` beats both switch-offs on the mean over assays with the paired
  interval excluding zero, as it did on RNAGym.
- **Fails to replicate** otherwise, and is reported as a failure to generalise beyond RNAGym, which
  would materially qualify every zero-shot claim in this work.
- Reported either way, with the per-assay table, since nine assays from one publication are not
  nine independent observations and the write-up must say so.

No model is fitted. `bhatt` has no free parameters; this is the frozen Foundation score applied to
new data.

---

# Amendment 21 (2026-12-05): distal rescue through the competing conformation

Written and committed before implementation.

## CT. Why the first test may have measured the wrong thing

Aim 3's held-out test (§14.3) failed on rescue AUROC, and the failure is entirely distal: pair-
restoring rescues score 0.71–0.96 while distal rescues sit at 0.485. On development, with **2,079
distal rescue events**, every predictor is at chance — ours 0.510, ΔMFE 0.489, Evo 2 0.488. That is
a well-powered null, not a sample-size problem.

But the proposal states the distal mechanism specifically: *"mutation A damages the functional fold
by stabilizing a competing pairing, and mutation B, elsewhere in the RNA, destabilizes that
competing pairing."* The statistic used so far is the interaction in agreement with the
**functional** fold,

    dS_AB = S(AB) - S(A) - S(B)

which measures the wrong object if the mechanism runs through a **competing** conformation. This
amendment tests the mechanism as written.

## CU. The competing conformation, defined before computing

Per assay, from the **wild-type** ensemble only, using no fitness data:

1. Draw 1,000 structures by stochastic traceback (`RNA.pbacktrack`), the standard way to sample a
   Boltzmann ensemble.
2. Discard samples whose agreement with the reference structure exceeds 0.5, leaving the
   non-functional part of the ensemble.
3. Take the **centroid** of the remaining samples -- the structure minimising expected base-pair
   distance -- as the competing conformation `c`.
4. If fewer than 50 samples survive, or the centroid has fewer than 3 base pairs, the assay has no
   identifiable competing fold and is **dropped and reported as dropped**.

For a variant, `C(x) = -(G_constrained(x, c) - G_ensemble(x))/RT`, the log-probability of the
competing fold, computed exactly as S2 is for the functional fold.

## CV. The test

For every double mutant AB with both singles measured:

    dC_AB = C(AB) - C(A) - C(B)

A distal rescue should show the double mutant destabilizing the competing fold **more** than its
singles predict, i.e. `dC_AB < 0`. Statistic: AUROC of `-dC_AB` separating distal rescues from
other doubles, exactly the comparison of §14.3, on development assays only.

## CW. Decision rule

- **Supports** the mechanism if median distal AUROC across assays exceeds **0.6**, the same bar the
  original C2 criterion set, and beats the functional-fold statistic's 0.510.
- **Refutes** it otherwise, and the conclusion is that distal rescue is not predictable from the
  folding ensemble, tested two ways on ~2,000 events, with the competing-fold version reported as
  the stronger test of the two.
- Pair-restoring rescues are reported alongside as the positive control; they should remain high.
- Reported either way. Nothing is fitted; both statistics are parameter-free.

## CX. Implementation deviation from CU, recorded before results exist

Amendment 21 CU specified sampling the wild-type ensemble by stochastic traceback
(`RNA.pbacktrack`). **That function returns nothing in this ViennaRNA 2.7.2 build** — `pbacktrack()`
gives `None` and `pbacktrack(n)` an empty tuple, for a minimal sequence with a valid partition
function, with and without `OPTION_PF`. Stochastic backtracking appears to be compiled out.

It is replaced by **deterministic enumeration**: `fc.subopt` over structures within 5 kcal/mol of
the MFE, each weighted by its Boltzmann factor `exp(-E/RT)` and renormalised over the enumerated
set. Everything else in CU is unchanged — discard structures recovering more than half the
reference base pairs, take the Boltzmann-weighted centroid of the remainder, require at least 50
surviving structures and at least 3 base pairs.

This is a closer approximation to the intended quantity than sampling would have been, since it is
exact within the window rather than Monte Carlo, and it is reproducible without a seed. The window
is fixed at 5 kcal/mol and not tuned. Assays where enumeration exceeds 20,000 structures are
**dropped and reported as dropped** rather than having the window narrowed to fit, since narrowing
per assay would be a free parameter chosen on the data.
