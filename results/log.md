# FOLD-FIT results log

Every number traces to a script and its arguments. Negative results are logged with the same detail as positive ones.

## 2026-10-25: Stage 0

- **Data:** RNAGym `fitness_prediction/` downloaded from Hugging Face. RNAGym `model_predictions.zip`, `fitness_MSAs.zip` and `fitness_assays_3D_structures.zip` came from marks.hms.harvard.edu. Predictions for the 39 out-of-scope mRNA assays were deleted to free disk space (they can be downloaded again).
- **Audit:** `scripts/audit_assays.py` checked all 31 structured assays. Every mutation string is 1-based and reconstructs the listed variant sequence from the WT. Soo_2021 has 589 NaN scores; Pitt_2010 has 24 duplicate sequences.
- **Reference structures:** `scripts/build_references.py` gives 18 Rfam-based references (cmalign) and 13 `mfe_fallback`. The first attempt used RNAGym's profile-HMM `.a2m` alignments and was abandoned: they soft-clip the sequence ends and lost, for example, the whole tRNA acceptor stem.
- **Split:** `scripts/build_registry.py` accepted seed 579. Held-out has 10 assays (GFP aptamer; HDV-like ×6; glmS; hairpin; pistol); development has 21. Written to `results/PREREG.md` before scoring.
- **PREREG amendment:** the tRNA anticodon definition changed from "CM consensus 34–36" to the structural rule (loop offsets 2–4 of the anticodon hairpin). The CM mapping is off by one: it gave CUA for tRNA-Arg(CCU). The change was made before any model result existed.
- **Tests:** `tests/test_physics.py` (7) and `tests/test_mechmix.py` (2) pass. One implementation detail surfaced: ViennaRNA soft constraints are integers in dcal/mol, so γ must be a multiple of 0.01 kcal/mol.
- **Update to PROJECT.md's published numbers:** RNAGym's current leaderboard (v0.1.1) uses signed Spearman over the ncRNA categories. Evo 2 40B scores 0.108 (ribozyme), 0.431 (tRNA), 0.097 (aptamer), 0.212 macro. The model_predictions.zip contains Evo 2 **7B**, not 40B, and older RNA-FM/RiNALMo scoring.
- **T2 baseline (implementation detail, decided before any T2 result):** the pre-registered "additive global-epistasis model fit on the same singles" is degenerate. With one free effect per mutation, any monotone readout h fits the singles exactly, so h, and therefore every double-mutant prediction, would be set by the prior alone. The additive baseline instead uses β_m = h⁻¹(y_m), with h learned by the ensemble-only model on the same singles; the double prediction is h(β_A + β_B). It uses no double-mutant data. Measured epistasis ε = y_AB − that prediction.
- **Identifiability simulation detail:** the simulation uses the fitted π, unless the fitted π is < 0.05 or > 0.95; then π_sim = 0.2, so that z is not degenerate.
- **T2 metric change (made during development, after a smoke test on one dev assay, Roberts_2023_hh; before any held-out result):** the pre-registered epistasis metric Spearman(ŷ_model − ŷ_add, y − ŷ_add) is biased. Both sides contain −ŷ_add, so they correlate even when the model has no interaction information. On Roberts_hh it reported 0.47 for MechMix while giving negative values for comparators, and the shared term likely drives that difference. It is replaced by:
  - (a) predicted interactions in each method's own terms, with no measured data: ΔS_AB = S(AB) − S(A) − S(B) for the ensemble, ΔS4 for MFE, s_AB − s_A − s_B for Evo 2, and the gated (1−q_A)(1−q_B)·ΔS_AB. These are scored with Spearman against measured ε and with rescue AUROC.
  - (b) the partial Spearman of each double-mutant prediction with y, given the additive prediction.

  Two predictors were added during development: "additive + ensemble epistasis" h(β_A + β_B + ΔS_AB), and its mechanism-gated version. Both must be frozen, with any others, before the held-out run.
- **Soft-score overflow fix (development, before any MechMix run):** for Soo_2021 (425 nt), soft(2.0) was NaN for all 5276 variants. The agreement bonus γN/RT ≈ 1380 overflows double precision even after ViennaRNA's MFE rescaling. `physics.soft_score` now uses the equivalent penalty form: energy +γ per disagreeing nucleotide, then + γN/RT. A new test checks it against the bonus form. Stored soft scores for the other 20 development assays were not recomputed; they match the new code to ≤ 5e-5 (float32 energies) on 15 random variants × 3 γ per assay. Soo_2021 was rescored with `scripts/compute_scores.py --split dev --assays Soo_2021_ribozyme`. The Foundation evaluation was rerun; its earlier output had Soo soft(2.0) = NaN.

## 2026-10-25: Foundation, development assays (exploratory)

Source: `scripts/foundation_eval.py` (no arguments) → `results/foundation_dev_summary.md`, `results/foundation_dev_spearman.csv`, `results/foundation_dev_s3_vs_lm.csv`. Scores come from `scripts/compute_scores.py --split dev --workers 10 --max-higher 5000`.

- **Median signed Spearman over the 21 development assays (all scored variants):**
  - soft(0.5) 0.201, soft(1.0) 0.199, soft(2.0) 0.189;
  - PSSM 0.183 (meaningful for tRNA only);
  - Nucleotide Transformer 0.165 (best LM by the pre-registered rule);
  - S3 0.145, RNA-FM 0.138, RNAErnie 0.133, S2 0.128;
  - Evo 2 7B 0.071;
  - S1 −0.029, S4 −0.039.
- **Pre-registered choice for MechMix:** soft(2.0), with median ρ = 0.149 on 1–2-substitution variants (soft(1.0) 0.136, soft(0.5) 0.124, S2 0.106, S3 0.082).
- **Against the best LM:** soft(2.0) beats it in 12/21 development assays and S3 in 9/21. The partial Spearman of S3 given the best LM is positive in 15/21.
- **By RNA type (median):**

  | RNA type | soft(2.0) | best LM |
  |---|---|---|
  | tRNA | 0.368 | 0.284 |
  | ribozyme | 0.139 | 0.162 |

  The single development aptamer (NELF-E) has S3 0.199 versus 0.058 for the best LM.
- **Stability does not predict function:** ΔG_ens (S1) and ΔMFE (S4) are about zero or negative. Only scores that measure agreement with the functional structure carry signal.
- **Negative results:**
  - **Janzen_2022 aminoacylation ribozymes** (5 assays, all with an MFE-fallback reference): S3 = −0.46 (fam31), −0.23 (fam21), −0.14 (fam1a1). Likely cause: the WT MFE is not the functional fold of these in-vitro-selected RNAs. A mutation that moves the ensemble away from the MFE may move it toward the active fold.
  - **Peri_2022 (Azoarcus group I):** S3 = 0.12 against 0.49 for the best LM, and the partial S3 | LM is −0.14. The Rfam group I consensus covers the core, but tertiary and pseudoknot structure (P3/P7) is missing from a nested reference.
  - **Kobori_2015_tw:** S3 ≈ 0 (p = 0.95). Only 5 randomized positions, near a pseudoknot.

## 2026-10-25: MechMix (Approaches 4 + 5), development assays (exploratory)

Source: `scripts/run_mechmix.py --score soft_2.0 --workers 10` → `results/mechmix/*.json`; summary via `scripts/summarize_mechmix.py` → `results/approach45_dev.md`. Held-out assays were not run.

- **Identifiability gate:** 18/21 pass (AUROC ≥ 0.8). The fails are the randomized-region libraries with 5–8 mutated positions: Kobori_2015_tw and Peri_2022 (AUROC undefined) and Soo_2021 (0.50). They are excluded from the biological summaries.
- **T1 (5-fold CV log predictive density):**
  - The mixture beats both switch-offs in 17/21 assays; median gain +0.024 nats per variant, 95% CI [0.004, 0.040] by bootstrap over assays.
  - Site-only is far better than ensemble-only (e.g. −1.16 vs −1.40 for the hammerhead): position identity explains more of within-assay variance than the folding score does.
  - **Negative:** the additive per-mutation model (3L parameters, trained with doubles) beats the mixture in 19/21. MechMix is an interpretable mechanism model, not the best within-assay predictor.
  - On Pitt_2010 (singles only, each mutation seen once) the additive model's CV log-density is degenerate (−4.9e5): unseen mutations plus a near-zero fitted σ. It is excluded from that comparison.
- **T3 (biology, 18 assays):**
  - Median 39% of positions are called "beyond-fold". 87% of deleterious singles fall at those positions, so the ensemble alone accounts for about 13%.
  - Site calls are more frequent at unpaired than paired reference positions in 11/18 assays, and in 5/6 Rfam-referenced ones.
  - **Hammerhead:** the calls cover the conserved core C20–A23, G25–A26 and G39–A42, i.e. CUGANGA + GAAA, and leave out the variable N (U24).
  - **tRNA-Arg (Li_2016):** the calls cover U8–C11, A14/A15, G18/G19, the anticodon loop and the T-loop.
  - P(site) correlates with tRNA PSSM conservation: 0.54 (Guy) and 0.47 (Li).
- **Pre-registered anticodon test:** pooled one-sided Mann–Whitney p = 0.015. Caveat: only Li_2016 has single or double mutants at the anticodon, so the test rests on 3 positions in one assay.
- **Reporting bug (found and fixed):** positions with no 1–2-substitution variants kept their random EM initialization in the JSON/CSV outputs. That affected the per-assay anticodon numbers for Domingo/Guy, but not the fits, likelihoods or predictions. Such positions are now reported as missing (`run_mechmix.t3_biology`, and the saved outputs were corrected the same way).
- **Degenerate readouts:** in several fits the sigmoid slides into its linear regime (b1 → 10^6–10^73, k → 0). The likelihoods are valid, but δ and b1 cannot be interpreted separately. We report site_effect_y = h(δ) − h(0) instead (median about −1.3 SD of transformed y).
- **T2 (singles → doubles; 13 assays with complete readouts):** median Spearman with doubles:

  | Predictor | Median Spearman |
  |---|---|
  | additive | 0.789 |
  | additive + ensemble epistasis | 0.771 |
  | MechMix | 0.548 |
  | ensemble-only | 0.105 |
  | Evo 2 | 0.023 |

  Partial Spearman beyond the additive prediction: MechMix 0.126, ensemble-only 0.080, Evo 2 0.032, MFE −0.013.
  - **Flaw in the T2 additive baseline:** it borrows h from the ensemble-only fit. Where that fit is weak, h is nearly flat and h⁻¹ clips many singles to the same value, which produced ties or constant predictions (Li_2016, OR4K15 and fam22 are missing from the T2 table) and a spurious jump between λ = 0 and λ = 0.05 (`scripts/explore_epistasis_weight.py`). **These T2 numbers should not be used.**
- **T2 robustness (`scripts/t2_robustness.py --score soft_2.0` → `results/t2_robustness_dev.md`; 16 assays):**
  - *Baseline-free rescue:* one single in the bottom quartile and the double beating both singles by ≥ 0.5 SD.
    - 546 rescues, of which 41 (7.5%) are pair-restoring.
    - Rescue AUROC: ensemble ΔS 0.586 (distal-only 0.542), Evo 2 0.544, MFE 0.502.
  - *Plain additive y_A + y_B plus λ·interaction:* λ is the pooled least-squares MLE, leave-one-assay-out.
    - **Ensemble:** λ ≈ 0.35; it improves Spearman in 11/16 assays, but the median gain is only +0.002. The partial correlation is 0.045 and the correlation with measured ε is 0.065.
    - **MFE ΔS4:** λ < 0; it improves 2/16.
    - **Evo 2:** λ ≈ 0; it improves 6/16, with no gain.
  - λ pooled over all 16 development assays = **0.359**. This is the candidate frozen value for the held-out run.
- **Reading of these results:**
  - The ensemble carries consistent but small information about how mutations combine, more than single-structure (MFE) or LM interactions.
  - It identifies pair-restoring compensatory doubles almost perfectly (AUROC ≈ 1.0 in the original T2 analysis) but explains little of the remaining 90%+ of positive epistasis.
  - Most harmful single mutations act at positions the folding model does not explain. These concentrate in unpaired, conserved, known catalytic, tertiary and decoding nucleotides.

## 2026-10-25: comparison with Evo 2 / RNAGym (exploratory, development only)

- **The rnagym.org table entry ("Evo 2: Spearman 0.276, AUC 0.636, MCC 0.212") uses the v0.1 metric.** RNAGym's `fitness/performance_fitness.py` (main branch, line 30) returns `abs(spearman)`, `max(auc, 1 − auc)` and `abs(mcc)`, averaged over all 70 assays, 39 of them coding or splicing. It is not comparable with our signed, ncRNA-only numbers.
- **The current RNAGym leaderboard** (v0.2 branch, `leaderboard/fitness/README.md`) uses signed Spearman on 29 ncRNA assays. Assays are averaged within each molecule (Domingo + Li are tRNA-Arg CCU; Zhang line1 mini + full are one molecule), then within category, then macro over 3 categories.
  - Evo 2 40B: ribozyme 0.10, tRNA 0.42, aptamer 0.10, macro 0.21.
  - EVmutation 0.30 (22/29 assays), RNA-2Di 0.22, mutation count 0.18.
  - Beck_2022 and Kobori_2016_osa are not in the v0.2 set.
  - The per-variant v0.2 predictions, including Evo 2 40B, are in `https://marks.hms.harvard.edu/rnagym/v0.2/data.tar.xz`, which returned HTTP 404 on 2026-10-25.
- **Development preview** with v0.2 aggregation on our scored variants (all singles and doubles plus ≤ 5000 higher-order per assay; 20 development assays in the v0.2 set):

  | Score | Macro | Ribozyme | tRNA | Aptamer |
  |---|---|---|---|---|
  | mutation count | **0.263** | 0.196 | 0.486 | 0.106 |
  | soft(2.0) | 0.205 | 0.148 | 0.345 | 0.123 |
  | Evo 2 7B | 0.183 | 0.078 | 0.452 | 0.019 |
  | S3 | 0.147 | | | |

  - **Negative:** the trivial mutation-count baseline beats our zero-shot score and Evo 2 7B on the aggregate.
  - **Within a fixed mutation count**, soft(2.0) beats Evo 2 7B on ribozymes at every count:

    | Mutations | soft(2.0) | Evo 2 7B |
    |---|---|---|
    | 1 | 0.10 | 0.04 |
    | 2 | 0.11 | 0.02 |
    | 3 | 0.21 | 0.02 |
    | 4 | 0.16 | 0.01 |

    It also wins on the aptamer. It loses on tRNA singles and doubles (0.25 vs 0.48, 0.25 vs 0.35).
  - Our Evo 2 7B values on this subsample (ribozyme 0.078, tRNA 0.452) are close to the leaderboard's (0.06, 0.41), a sanity check that the evaluation matches RNAGym's.
- **Parameter-free combinations (exploratory, development only; equal-weight rank sums, v0.2 aggregation over 20 dev assays):**

  | Combination | Macro | tRNA | Ribozyme | Aptamer |
  |---|---|---|---|---|
  | soft(2.0) + mutation count + Evo 2 7B | **0.278** | 0.556 | 0.171 | 0.106 |
  | soft(2.0) + mutation count | 0.271 | 0.495 | 0.177 | 0.139 |
  | mutation count alone | 0.263 | | 0.196 | |
  | Evo 2 7B + mutation count | 0.246 | | | |
  | soft(2.0) + Evo 2 7B | 0.238 | | | |

  - The gain comes almost entirely from tRNA. On ribozymes, no combination beats mutation count alone.
  - For the in-vitro-selected Janzen ribozymes (no homologs; EVmutation cannot score them), mutation count (median 0.098) beats every score.
  - For reference only: the leaderboard (all 29 assays, all variants, not comparable) has EVmutation at 0.30, RNA-2Di 0.22 and Evo 2 40B 0.21.
  - These combinations were chosen after seeing development data. Any of them would have to be frozen before a held-out test.

---

## 2026-11-29 — Leaderboard comparability, reference-structure audit, reference-free score

### 1. Our evaluation was not comparable with the RNAGym leaderboard

Cloned `MarksLab-DasLab/RNAGym` and read `fitness/performance_fitness.py` and
`leaderboard/fitness/README.md`. The official metric (leaderboard v0.1.1) is:

1. per assay, **signed** Spearman over **every** variant in the assay (WT dropped, NaN scores dropped);
2. per RNA type, the unweighted **mean** over that type's assays;
3. macro = unweighted mean of the three type means (Ribozyme n=26, tRNA n=3, Aptamer n=2).

Two mismatches on our side, both now fixed:

- **We reported a median over assays, not a mean of type means.** The macro weights each RNA type
  equally, so the 3 tRNA assays carry a third of the total weight. Our medians were not comparable.
- **We subsampled.** `compute_scores.py` scored all singles and doubles plus at most
  `--max-higher 5000` higher-order variants. RNAGym scores all of them. Guy_2014_tRNA was
  14562/25491 and Li_2016_tRNA 18192/65536, which is why our recomputed LM numbers on the 3 tRNA
  assays did not reproduce the published type mean.

`scripts/rnagym_leaderboard_eval.py` now reproduces the official aggregation exactly.
`compute_scores.py --max-higher 0` scores every variant; a full dev re-score (435,933 variants,
~4.7 h at 10 workers) is running. The 31 assays in our registry match the leaderboard's
26/3/2 split exactly.

The published signed leaderboard is saved at `data/raw/leaderboard_signed_3ncRNA.csv`
(Evo 2 40B 0.2120, RNA-ERNIE 0.1937, Evo 2 7B 0.1904, NT 0.1203).

### 2. Rfam reference structures are thermodynamically implausible (`scripts/reference_quality.py`)

Measured on the wild type of each assay: `P(s*)` vs `P(s_MFE)` under the same Turner model, and
expected agreement with s*. Results in `results/reference_quality.csv`.

| reference source | median log10 P(s*)/P(s_MFE) | median agreement with s* |
|---|---|---|
| Rfam (cmalign) | **-5.11** | 0.644 |
| MFE fallback | 0 (by construction) | 0.879 |

The gap widens with length: Spearman(length, log10 ratio) = **-0.653, p = 0.0033** (n=18 Rfam
assays). The worst cases are the long ribozymes, where the reference is effectively never visited
by the ensemble: Soo_2021 (425 nt) 1e-50 vs 5e-06, Peri_2022 (197 nt) 2e-47 vs 5e-03,
Kobori_2015_p4 (190 nt) 3e-44 vs 1e-03. tRNAs and the short ribozymes are fine (ratio 0.06-0.003).

**Consequences.** S2 = log P(all reference pairs) is a difference between vanishingly small numbers
on those assays and should not be used (the proposal already dropped it). It also explains the
otherwise backwards Foundation result that S3 does better on `mfe_fallback` assays (median 0.194)
than on `rfam` assays (0.124): the Rfam consensus is a better *biological* reference but a worse
*thermodynamic* one, and S3 is computed under the thermodynamic model.

This is reported as a finding, not hidden. It is also the quantitative answer to the two peer
reviewers who asked about MFE-fallback circularity: the fallbacks are not the weak references here.

### 3. New reference-free score: ensemble overlap (`src/foldfit/physics.py`)

Both problems above come from anchoring to a single inferred structure. Added a score that needs
no s* at all, comparing the variant's pair-probability marginals with the wild type's:

    overlap(x) = (1/N) sum_i [ sum_j P_x(i.j) P_wt(i.j) + P_x(i unpaired) P_wt(i unpaired) ]

the probability that a structure drawn from the variant ensemble and one drawn from the WT
ensemble put a uniformly chosen nucleotide in the same pairing state. S3 is the special case where
P_wt is replaced by a point mass at s*. Also computing the Bhattacharyya coefficient over the same
per-nucleotide state distributions. Reported WT-relative, so a variant whose ensemble is *more*
concentrated on the WT's modal fold than the WT itself scores above 0.

Correctness checks (passed): marginals symmetric, per-nucleotide state probabilities sum to 1,
agreement recomputed from our matrix matches `fc.ensemble_defect` to 8 decimals, self-Bhattacharyya
is exactly 1. Runtime overhead 1-2%, since `bpp()` was already being computed.

**Not yet evaluated** — the dev re-score has to finish first.

### 4. The leaderboard harness is validated against the published numbers

Recomputed each published model's tRNA type mean from the cached per-variant scores, over all 3
tRNA assays with every variant, and compared with `leaderboard_signed_3ncRNA.csv`:

| model | ours | published | match |
|---|---|---|---|
| Evo 2 (7B) | 0.3867 | 0.3867 | yes |
| RNA-ERNIE | 0.4161 | 0.4161 | yes |
| Nucleotide Transformer | 0.3166 | 0.3166 | yes |
| Evo 1.5 | 0.3850 | 0.3850 | yes |
| Evo 1 | 0.0948 | 0.0948 | yes |
| GenSLM | -0.0934 | -0.0934 | yes |
| RNA-FM | 0.4638 | 0.3342 | **no** |
| RiNALMo | 0.2597 | 0.3910 | **no** |

Six of eight agree to four decimals, so the aggregation is exactly the leaderboard's. The two
that disagree are precisely the two the leaderboard README says were **rescored** for v0.1.1:
our cached copies are the superseded scoring (old RiNALMo looked the mutant base up in an
RNA-form sequence against a DNA alphabet; old RNA-FM used a single unmasked wild-type pass
instead of masked marginals). They are now excluded by default in
`scripts/rnagym_leaderboard_eval.py` (`--include-stale` to see them). This matters: the stale
RNA-FM score is 0.13 too high on tRNA, which would have flattered a comparator.

### 5. Early result: the reference-free score is our best, on 16 of 21 rescored dev assays

Official metric, signed Spearman, macro over type means (Ribozyme 12, tRNA 3, Aptamer 1):

| score | Ribozyme | tRNA | Aptamer | macro |
|---|---|---|---|---|
| **bhatt (ensemble Bhattacharyya)** | 0.0997 | 0.2815 | 0.2745 | **0.2185** |
| soft(0.5) | 0.0866 | 0.2981 | 0.2007 | 0.1951 |
| RNA-ERNIE | 0.0852 | 0.4161 | 0.0681 | 0.1898 |
| Nucleotide Transformer | 0.1155 | 0.3166 | 0.0579 | 0.1633 |
| Evo 2 (7B) | 0.0687 | 0.3867 | 0.0189 | 0.1581 |
| overlap | 0.0426 | 0.2494 | 0.1802 | 0.1574 |
| S3 (agreement, the old primary) | 0.0200 | 0.1627 | 0.1990 | 0.1272 |

Not yet comparable with the published macro (that uses all 31 assays; this is 16 dev assays), and
the single aptamer makes a third of the macro here. But the ordering is informative: the
reference-free Bhattacharyya score beats S3 by 0.09 macro and beats every language model we can
score. Its advantage is concentrated exactly where the reference-structure audit predicted, on
the Rfam assays whose consensus the energy model does not fold into.

**Still to do before any claim:** finish the 5 remaining dev assays, then the combination model.

### 6. Spike-and-slab mechanism model (`src/foldfit/models/spikeslab.py`)

Replaces the single shared penalty `delta` with a per-position effect under a Gaussian slab:

    z_p ~ Bernoulli(pi);  beta_p ~ N(0, tau^2)
    phi_i = alpha * S_i + sum_{p in M_i} z_p beta_p;   y_i ~ N(h(phi_i), sigma^2)

This makes the per-position additive model a *member of the family* (pi = 1) rather than an
outside competitor, which was the flaw in the first MechMix: it could only ever lose that
comparison. Four nested modes give the three tests that matter: `full` vs `ensemble_only`
(are beyond-fold positions needed), `full` vs `site_only` (alpha = 0, so this is the test of
whether the ensemble adds beyond free per-position effects), `full` vs `additive` (does
sparsity help).

Tests in `tests/test_spikeslab.py`, all passing: ELBO non-decreasing in all four modes, latent
labels recovered from simulated data with AUROC > 0.8, alpha recovered to within 60% of truth,
and - the important negative control - **alpha collapses to ~0 when the folding score is
replaced by pure noise**, so a positive alpha on real data means something.

Two implementation notes, both found by testing:
- Left unbounded, L-BFGS drives the readout to b1 ~ 6.8e3 with a large negative offset, making
  the sigmoid locally linear so the readout absorbs signal that alpha should carry (alpha went
  to 1e-4 on data simulated with alpha = 1.5). The readout is now box-constrained to the scale
  of y.
- One Brent search per position per M-step was far too slow. Each variant touches at most two
  positions, so the gradient and Gauss-Newton curvature for all beta_p are now accumulated in a
  few vectorised passes with a backtracking Newton step. Tests went from 24 s to 6.5 s.

**First real-data finding:** on `Roberts_2023_hh_ribozyme`, pi goes to 1.0 - every position is
called beyond-fold. With ~200 variants per position that is the correct Bayesian answer rather
than a bug: essentially every position has *some* detectable effect the fold does not explain.
So the binary question is the wrong one, and the informative quantity is the *size* of each
position's beyond-fold effect, beta_p, which also gives the continuous ranking the peer reviewer
asked for instead of hard labels. Added `variance_decomposition()` to report the share of latent
fitness variance carried by the fold versus by position effects, which is the direct quantitative
form of the proposal's Aim 1 question.

### 7. Covariance-model (SCFG) scores — the missing evolutionary comparator

The released leaderboard contains only language models; no alignment-based model appears in
v0.1.1 (EVmutation exists only on the unreleased dev branch). We have Rfam CMs on disk from the
reference-structure step and Infernal installed, so `scripts/cm_scores.py` scores every variant
with `cmalign --sfile`, taking the bit score as a log-likelihood ratio and reporting it relative
to the wild type.

Why a CM rather than a profile HMM. A covariance model is an SCFG over (sequence, structure), so
it scores base pairs *as pairs* and therefore carries covariation: breaking a conserved pair is
penalised and the compensating mutation on the partner is not. Our existing `pssm` is a profile
HMM and treats positions independently, which is why it was near-useless (0.025 on Domingo). The
CM is also the *same model class* as the folding ensemble — both SCFGs — differing only in where
the parameters come from, covariation across homologs versus nearest-neighbour thermodynamics.
That makes "does the thermodynamic ensemble add anything beyond covariation" a demanding question
rather than a straw man.

Throughput: ~370 sequences/s per core on a 72 nt tRNA CM, so the whole benchmark is feasible.
18 of 31 assays have an Rfam family; the rest get NaN and the combination treats a missing source
as contributing its prior mean.

First two assays, and the CM is strong:

| assay | cm | best LM | bhatt |
|---|---|---|---|
| Roberts_2023_hh_ribozyme | **0.437** | 0.403 (Evo 2) | 0.188 |
| Domingo_2018_tRNA | 0.373 | 0.570 (RNA-ERNIE) | 0.306 |

On the hammerhead the covariance model beats every language model. If that holds across the
other families it is a benchmark finding in its own right, since nobody has run an alignment-based
model on the released RNAGym leaderboard.

**Caveat to disclose:** for natural RNAs (tRNA, hammerhead, HDV) the wild type is probably
represented in the Rfam alignment the CM was built from. That is standard for evolutionary
predictors and applies equally to EVmutation, but it should be stated. It does not apply to the
in-vitro-selected ribozymes, which have no family at all.

### 8. Data fix: Tome_2014_GFP_aptamer had the wrong Rfam family

The registry listed `rfam_family = CPEB3_ribozyme` for a GFP-binding aptamer. `family_group` and
the MFE fallback were correct, so the split and the reference structure were unaffected, but it
would have scored the aptamer against a ribozyme covariance model. Cleared, with a note in the
registry. Found while mapping families to CM files.

### 9. Hierarchical combination (`scripts/combine_hier.py`)

The right weighting is not the same across RNA types — folding carries the ribozyme signal,
language models carry the tRNA signal — but one development aptamer makes independent per-type
fits impossible. So the combination is hierarchical:

    y_i ~ N(x_i' w_{t(i)}, sigma^2),   w_t = w_0 + u_t,   u_t ~ N(0, lambda^2 I)

MAP in the stacked parameter [w_0; u_Ribozyme; u_tRNA; u_Aptamer], closed form. lambda controls
pooling: 0 recovers a single shared weight vector, infinity recovers independent per-type fits.

**Methodological fix made during this work:** the first version chose lambda on the same
leave-one-group-out loop it reported, which leaks the scored group into a hyperparameter. It is
now nested — lambda is selected by an inner leave-one-group-out over the training groups only.

### 10. How much of the leaderboard is mutation counting? (`scripts/count_confound.py`)

RNAGym's own README notes that 99.4% of ncRNA variants are multi-mutants. Within a library the
number of substitutions predicts fitness on its own, so any score that simply falls as mutations
accumulate earns correlation without identifying *which* mutations matter. We measured this for
every score on 17 rescored dev assays: raw Spearman, Spearman partialling out the mutation count
(rank residualisation), and the score's own correlation with count.

**Fraction of raw signal that survives the control** (per-assay means, unweighted, n=17):

| score | raw | partial | retained |
|---|---|---|---|
| cm (covariance model, n=2) | 0.405 | 0.346 | 85% |
| soft(0.5) | 0.139 | 0.089 | **64%** |
| bhatt | 0.151 | 0.088 | 58% |
| Evo 2 (7B) | 0.119 | 0.066 | 56% |
| S3 | 0.070 | 0.036 | 52% |
| RNA-ERNIE | 0.146 | 0.066 | 46% |
| **Nucleotide Transformer** | 0.154 | 0.051 | **33%** |

On the 7 libraries with 3+ mutations it is starker: Nucleotide Transformer goes from raw 0.226 to
partial **-0.006** with a 0.625 correlation to mutation count, i.e. essentially no signal beyond
counting. RNA-ERNIE goes 0.255 -> 0.075 (count correlation 0.561).

Paired Wilcoxon on the drop (raw - partial), our score vs each LM, same assays:

| contrast | difference in drop | p |
|---|---|---|
| S3 vs NT | -0.070 | 0.0006 |
| soft(0.5) vs NT | -0.053 | 0.0016 |
| bhatt vs NT | -0.041 | 0.0061 |
| S3 vs RNA-ERNIE | -0.045 | 0.0229 |
| soft(0.5) vs RNA-ERNIE | -0.029 | 0.0494 |
| bhatt vs Evo 2 | +0.010 | 0.098 (n.s.) |

Negative means our score is less count-driven. The thermodynamic scores are significantly less
count-driven than Nucleotide Transformer and RNA-ERNIE; Evo 2 is comparable to ours.

**On the leaderboard's own type-weighted macro, with count controlled** (bootstrap over assays
within type, 5000 resamples):

| contrast | difference | 95% CI | P(>0) |
|---|---|---|---|
| bhatt - NT | +0.116 | [+0.072, +0.150] | 1.000 |
| bhatt - Evo 2 (7B) | +0.067 | [+0.018, +0.120] | 0.998 |
| bhatt - RNA-ERNIE | +0.051 | [-0.005, +0.101] | 0.963 |

**Honesty note.** The bootstrap over the macro and a paired per-assay Wilcoxon disagree
(bhatt vs Evo 2: 8/17 assay wins, p=0.96, despite a significant macro gain). The macro weights
each RNA type equally, so the single development aptamer carries a third of it. Both must be
reported; the type-weighted claim is the leaderboard's metric but is unstable at this sample
size, and the per-assay claim is the conservative one. The robust, weighting-independent finding
is the differential count-dependence above, not a headline macro win.

---

## 2026-11-30 — Planned cluster work (specification, not yet run)

Written for the SCC session. None of this has been run; each item is a full re-fold of all 31
assays (~56 CPU-hours, 857k variants) which is why none of it happened on the laptop. All of it
is development-set work: **none of these may touch held-out assays until the dev comparison is
finished and the choice is frozen and logged here.**

Run order if compute is limited: (1) then (3) then (2). Item 1 attacks a weakness we have
already quantified, item 3 is the most novel, item 2 is a robustness check we promised.

### 1. SHAPE-constrained reference structures

**Why.** `scripts/reference_quality.py` found the Rfam-derived reference s* is thermodynamically
implausible (median P(s*)/P(s_MFE) = 1e-5.1, falling to 1e-50 for the long ribozymes), and both
peer reviewers asked about reference quality. The submitted proposal commits to this: "we can
build references from RNAGym's chemical-probing data." A probing-derived reference is independent
of both the Turner model and of covariation, so it breaks the circularity in the MFE fallbacks
and the implausibility of the Rfam references at once.

**Data.** RNAGym ships `secondary_structure_prediction/` on HuggingFace; we have never downloaded
it. **First step is to check coverage** — how many of our 31 wild types appear there, and whether
the reactivities are SHAPE or DMS. If coverage is only a handful of assays, this becomes a
validation experiment rather than a replacement (see below).

```python
snapshot_download("Marks-lab/RNAgym", repo_type="dataset",
                  allow_patterns=["secondary_structure_prediction/*"],
                  local_dir="data/raw/rnagym_2d")
```

**Method.** Deigan pseudo-energies, the standard soft-constraint form:
`dG_SHAPE(i) = m * ln(reactivity_i + 1) + b` with m = 1.8, b = -0.6 kcal/mol. ViennaRNA exposes
this directly as `fc.sc_add_SHAPE_deigan(reactivities, m, b)`. Fold the **wild type only** with
the constraint, take the resulting MFE as the new s*, then score every variant against that
fixed s* exactly as now (never re-derive s* per variant — PROJECT.md shared definitions).

**Two deliverables, and the second matters more:**
- *Replacement*: re-run the s*-anchored scores (S3, soft(gamma), S2) against the probing-derived
  reference and compare with the current Rfam/MFE references on dev.
- *Validation*: where both a probing reference and an Rfam reference exist, report their
  agreement. That is an independent experimental test of the claim that Rfam references are wrong
  for these RNAs, which is currently argued only from the energy model's own numbers.

Note the reference-free scores (`bhatt`, `overlap`) need no s* and are unaffected; this item is
about whether the anchored scores can be rescued.

### 2. Temperature and energy-parameter sensitivity

**Why.** The submitted proposal's pitfalls section commits to it: "The energy model assumes
equilibrium at 37 C, so we analyze assays that measure cleavage during transcription separately
and test alternative temperatures and energy parameters." Several assays are co-transcriptional
cleavage or in-vitro selections not at 37 C.

**Method.** Re-run `compute_scores.py` with the folding temperature set before any fold compound
is created:

```python
import RNA
RNA.cvar.temperature = T      # degrees C; must be set before RNA.fold_compound()
```

Sweep T in {25, 30, 37, 42}. 37 C is what every current number uses. Optionally also an
alternative parameter set (`RNA.params_load_RNA_Andronescu2007()`) as a separate run.

**Discipline — this is a robustness check, not a tuning knob.** Choosing the best temperature per
assay after seeing correlations is test-set tuning and is forbidden by PROJECT.md working rule 1.
Permitted outputs are: (a) report sensitivity, i.e. how much each assay's Spearman moves across
temperatures, as a robustness statement; or (b) select a **single global** temperature on
development assays only, freeze it, log the choice here with the date, and apply it unchanged to
held-out. Not per-assay selection, under any circumstances.

### 3. Covariance-consensus reference for the Bhattacharyya score

**Why.** The most novel of the three, and the one with the clearest mechanism. Our best score
compares the variant ensemble with the *wild-type thermodynamic* ensemble; our best single
predictor overall is the covariance model. This fuses them: compare the variant's thermodynamic
ensemble with the *covariation-derived* distribution over pairings. Both objects are SCFG
posteriors over the same space, so the comparison is well posed, and it asks a sharper question
than either alone — has the mutation moved the ensemble away from what evolution conserves,
rather than away from what this particular wild type happens to fold into.

**Method.**
1. Sample a structure-annotated alignment from each Rfam CM: `cmemit -a -N 2000 <family>.cm`.
2. Map the consensus columns onto the wild type (the mapping already exists in
   `scripts/build_references.py`) and count pairing frequencies to get `P_CM(i.j)` and
   `P_CM(i unpaired)` — an empirical marginal distribution, the covariation analogue of the
   thermodynamic `pair_marginals()`.
3. Score with the existing `ensemble_overlap(P_var, unp_var, P_CM, unp_CM)` in
   `src/foldfit/physics.py`. No new maths; it is the same function with a different reference
   distribution.

Applies only to the 18 assays with an Rfam family. Compare against `bhatt` (WT-referenced) on
those 18. A sanity check worth doing first: the WT's own overlap with `P_CM` should be high for
tRNA and low for the long ribozymes, matching `results/reference_quality.csv`.

### Not planned, and why

- Re-folding to add more divergence measures (Jensen-Shannon, Renyi) — Hellinger is a monotone
  function of Bhattacharyya so it cannot change a Spearman, and the rest are speculative. Not
  worth 56 CPU-hours.
- Per-assay temperature selection — test-set tuning, see above.

---

## 11. Why the alignment baselines fail on ribozymes: the MSAs do not cover the mutations (2026-11-30)

`scripts/compute_scores.py --split held-out` crashed overnight on `Kobori_2018_ribozyme` with
`AssertionError: WT not found in a2m`, having already folded seven held-out assays. Two bugs and
one finding came out of it.

**Bug 1 (robustness).** `score_assay` caught only `FileNotFoundError` around the PSSM, so an
`AssertionError` from `PSSM.__init__` propagated and killed the run *after* the expensive folding
was done and before the parquet was written. Several CPU-hours were lost. The handler now catches
any exception, prints it, and records `pssm = NaN`: a secondary baseline that cannot be built must
never discard a folding run.

**Bug 2 (the WT lookup).** `PSSM.__init__` located the WT inside the a2m with `seq.find(wt)`.
That fails on the three Kobori constructs for two compounding reasons: the a2m carries the 17-nt
T7 leader `UAAUACGACUCACUAUA`, and the library's randomised region is masked with `N`. Replaced
with `evo.wt_offset`, which matches `N` as the any-nucleotide wildcard HMMER means it to be. All
three now resolve at offset 17.

**The finding.** With the lookup fixed, the PSSM is *identically zero* on all three — because every
mutated position falls on an insert state. Quantified across the whole benchmark
(`results/msa_coverage.csv`, label-free, computed from the HMM match-state map alone):

| | |
|---|---|
| assays with an RNAGym MSA at all | 12 / 31 |
| of those, median fraction of the WT covered by match states | 0.762 |
| of those, median fraction of *mutated* positions inside the model | 0.545 |
| of those, assays with **zero** mutated positions in the model | 4 (both Kobori 2015 aptazymes, Kobori 2018, Soo 2021) |
| **assays where an alignment baseline can say anything at all about the mutations** | **8 / 31** |

By RNA type: tRNA 3/3 usable, ribozymes 5/26, aptamers 0/2.

This is a mechanistic explanation for the shape of the published leaderboard. Alignment- and
homology-based models score ~0.46 on tRNAs and ~0.20 on ribozymes not because ribozymes are
intrinsically harder, but because for 21 of 26 ribozyme assays there is no homologous family whose
model covers the mutated nucleotides. The engineered constructs are the clearest case: the Kobori
2015 aptazymes are purine-aptamer/ribozyme chimeras, and the library mutates exactly the engineered
fusion region that no single Rfam family describes. A folding ensemble has no such requirement — it
is computed from the variant's own sequence — which is the structural reason to expect a
thermodynamic score to carry signal precisely where evolutionary scores cannot.

Reported as a limitation of the baselines, not as a win: it says the comparison on ribozymes is
against models operating outside their domain, and the report must say so rather than claim the
baselines are simply weak.

**Rfam assignment of the Kobori 2015 aptazymes is ambiguous.** Our own `cmscan` table
(`data/processed/rfam/cmscan.tbl`) has both constructs hitting both RF00167 (Purine) and RF01788
(drz-agam-2-2), as two-module chimeras should: j12 scores 62.6 bits to RF00167 and 40.5 to RF01788;
p4 scores 60.0 to RF00167 and 44.9 to RF01788. The registry records j12 as Purine (its top hit) and
p4 as drz-agam-2-2 (*not* its top hit); RNAGym's own MSA directories make the opposite assignment
for both. Left exactly as recorded: these are held-out assays, the choice was made before any
held-out scoring, and changing a reference structure now would be a post-hoc decision on test data.
It is a caveat on S2/S3 for these two assays only. The primary score (`bhatt`) is reference-free and
does not depend on the assignment at all, and the PSSM is correctly `NaN` here because no mutated
position lies in either model.

---

## 12. THE ONE-SHOT HELD-OUT EVALUATION (2026-11-30)

`python scripts/final_eval.py --split held-out`, run once, after all 10 held-out assays were folded
over every variant (235,219 total, no subsampling) and after PREREG Amendment 2 was written. Raw
output in `results/final_eval_heldout_output.txt`, per-assay table in `results/final_eval_held-out.csv`.
Split: 9 ribozymes + 1 aptamer, 0 tRNA, in 5 family groups.

### 12.1 The pre-registered primary test PASSES

`bhatt`, the reference-free ensemble Bhattacharyya coefficient — no reference structure, no free
parameters — against the two stability-only baselines:

| test | macro diff | within-type 95% CI | family-group 95% CI | paired Wilcoxon |
|---|---|---|---|---|
| bhatt − S1 (ΔG_ensemble) | **+0.1926** | [+0.107, +0.293] | [+0.041, +0.413] | p = 0.0059 |
| bhatt − S4 (ΔMFE) | **+0.2043** | [+0.112, +0.299] | [+0.042, +0.426] | p = 0.0059 |

On the nine ribozymes alone the gaps are +0.353 and +0.361, winning 8/9 assays. Significant under
the pre-registered bootstrap, under the stricter family-group cluster bootstrap, and under the
paired per-assay test. **This is the project's central hypothesis test and it survived.** How a
mutation *reshapes* the pairing-state distribution predicts function; how much it *destabilises*
the RNA does not. S1 and S4 are in fact anti-correlated with fitness on held-out (−0.13, −0.14).

### 12.2 Our folding scores beat every language model on held-out ribozymes

Nine-ribozyme means. `soft_γ` is the soft functional-ensemble log-probability, a pre-declared
secondary score; all three γ were declared before held-out and all three are reported — γ was not
selected here.

| score | ribozyme mean | count-controlled |
|---|---|---|
| soft_1.0 | **0.3535** | 0.2997 |
| soft_2.0 | 0.3384 | 0.2816 |
| cm (Infernal covariance model) | 0.2914 | 0.2691 |
| soft_0.5 | 0.2789 | 0.2196 |
| **bhatt (primary)** | **0.2208** | 0.1693 |
| overlap | 0.1556 | 0.1194 |
| RNA-ERNIE (best dev LM, fixed in E-bis) | 0.1414 | 0.0398 |
| S3 | 0.1111 | 0.1077 |
| Nucleotide Transformer | 0.0877 | 0.0157 |
| Evo 2 (7B) | 0.0164 | −0.0012 |
| Evo 1.5 / GenSLM / Evo 1 | 0.008 / −0.090 / −0.112 | |
| S1 / S4 | −0.132 / −0.140 | |

`soft_1.0` vs the language models, family-group cluster CI and paired Wilcoxon:

| comparison | diff | cluster 95% CI | wins | Wilcoxon |
|---|---|---|---|---|
| vs RNA-ERNIE | +0.2121 | [+0.052, +0.258] | 9/9 | 0.0039 |
| vs Nucleotide Transformer | +0.2658 | [+0.041, +0.332] | 8/9 | 0.0078 |
| vs Evo 2 | +0.3372 | [−0.057, +0.450] | 8/9 | 0.0117 |

All three γ beat RNA-ERNIE and NT with cluster intervals excluding zero, so the result is not an
artefact of the γ choice. Against Evo 2 the paired test is significant and the cluster interval is
not; by our own rule (PREREG F: where they disagree, prefer the conservative statement) we claim
only that `soft` is ahead of Evo 2 on 8 of 9 assays.

Evo 2 is **negative** on four of nine held-out ribozymes (Beck −0.17, Roberts-CPEB3 −0.17,
Roberts-hairpin −0.11, Roberts-HDV −0.05) — all HDV-like or hairpin folds, exactly where a folding
ensemble does well.

### 12.3 We do NOT beat the covariance model, and a sensitivity check says so clearly

The Infernal covariance model is the strongest single score on held-out. `soft_1.0` is nominally
ahead of it (+0.062) but the interval includes zero and it wins only 4/9 assays. `bhatt` is behind
it (−0.071, cluster CI [−0.191, −0.025], 2/9 wins).

Worse, that near-tie is carried by two assays. The two Kobori 2015 aptazymes are 255 variants each,
are `soft_1.0`'s two best assays (0.558, 0.769), and are precisely the two whose Rfam reference
assignment is ambiguous (section 11). Dropping them:

| score | all 9 | 7 assays | change |
|---|---|---|---|
| soft_1.0 | 0.3535 | 0.2650 | −0.089 |
| bhatt | 0.2208 | 0.1515 | −0.069 |
| **cm** | 0.2914 | **0.3756** | **+0.084** |
| RNA-ERNIE | 0.1414 | 0.1193 | −0.022 |

On those 7 assays `soft_1.0 − cm = −0.111` (2/7 wins, p = 0.078) and `bhatt − cm = −0.224`
(**0/7 wins**, p = 0.0156). **Conclusion to report: the covariance model is at least as good as our
best folding score, and better than our primary one.** We do not claim otherwise.

What *does* survive the sensitivity check is the language-model comparison: on the same 7 assays
`soft_1.0` beats RNA-ERNIE by +0.146 (7/7, p = 0.0156), NT by +0.172 (6/7, p = 0.031) and Evo 2 by
+0.266 (6/7, p = 0.047).

### 12.4 Complementarity with Evo 2: suggestive, not established

Partial Spearman of `bhatt` given Evo 2: +0.1003, positive in 8/10 assays. Within-type CI
[+0.043, +0.153] excludes zero — the pre-registered criterion passes. The family-group cluster CI
[−0.016, +0.259] does **not**. Amendment 2 H-bis committed us to interpreting the cluster interval,
so this is recorded as **a failed test**: the proposal's complementarity claim is directionally
supported on held-out but not statistically established with 5 family groups.

### 12.5 The count confound reverses on held-out, in our favour

Controlling for the number of substitutions *raises* our macro (bhatt 0.082 → 0.103) and *lowers*
every language model's (Evo 2 0.118 → 0.059, NT −0.074 → 0.034 aside). On the nine ribozymes
RNA-ERNIE loses 72% of its signal under the control (0.141 → 0.040) while `soft_1.0` loses 15%
(0.354 → 0.300). This replicates section 9's development finding on untouched data.

### 12.6 The macro over type means is not interpretable here, as pre-specified

Held-out has no tRNA assay, so the leaderboard macro averages two type means and
`Tome_2014_GFP_aptamer` — 417 variants, 0.18% of the split — carries half of it. It is the one
assay where `bhatt` is negative (−0.057) while Evo 2 reaches +0.220, which alone moves our macro
from 0.221 to 0.082. Amendment 2 G-bis demoted this number before it was computed; the
nine-ribozyme section is the readout we interpret. The macro is reported in full anyway.

### 12.7 The one clear failure

`Kobori_2018_ribozyme` (pistol, 16,383 variants) is the only held-out ribozyme where `bhatt` is
negative (−0.111, −0.169 count-controlled). `soft_1.0` recovers to +0.127 and `cm` to +0.088, so
the reference structure helps where the reference-free score fails. The pistol fold involves a
pseudoknot that ViennaRNA's nearest-neighbour model cannot represent — the most likely explanation,
and a candidate for the pseudoknot-aware check in the planned cluster work. Reported as a negative
result, not excluded.

### 12.8 What we may and may not claim in the report

Supported: ensemble reshaping beats ensemble stability, decisively and pre-registered; folding-based
probabilistic scores beat all six published language models on held-out ribozymes, robustly to γ and
to the sensitivity check; the language models' advantage on tRNA does not transfer to ribozymes, and
section 11 explains why.

Not supported, must be stated: we do not beat the Infernal covariance model; complementarity with
Evo 2 fails the stricter interval; the held-out macro is dominated by one 417-variant assay; nine
ribozymes in four family groups is thin, and every cluster interval here is wide for that reason.

---

## 13. SCC session, 2026-11-30 (00:00–10:50): restored, plus item 2 results

**Why this section is here.** These subsections 1–6 were written on SCC between 00:00 and 09:50 and
were lost when the laptop's `final_project` was copied onto SCC after the held-out evaluation
(section 12). The copy preserved the laptop's timestamps and replaced `results/log.md`,
`results/final_eval_dev.csv`, `src/foldfit/physics.py`, `src/foldfit/structures.py` and
`scripts/compute_scores.py`. Restored verbatim from the session transcript; the only edits are the
two marked notes. Subsections 7–8 are new.

Timing, for the record: everything in 1–6 used development assays only, and none of it was seen by
the laptop session that ran section 12. Subsection 7's sweep was submitted at 00:28 and its
20-assay analysis run at 09:37, before section 12 existed; the 21st assay (Soo at 25 °C, started
09:35) finished at 10:37, after section 12 had been read here. Nothing in 7 was chosen or changed
in light of section 12, and 7 changes nothing in it.

### 1. Port to SCC

Environment and job scripts: `docs/SCC.md`, `scripts/scc/array.sh`. One setup step was missing
from the laptop instructions: `pip install -e .`. The scripts import `foldfit`, and pytest hid the
gap because it adds `src/` to the path itself. On SCC, 18/18 tests pass, and the smoke test
reproduces the laptop numbers: 9045 variants from `compute_scores.py` and 9045/9045 CM-scored
for `Roberts_2023_hh_ribozyme`.

### 2. The laptop held-out run crashed; fixed, not yet rerun

*Superseded by section 11:* the laptop fixed the same crash differently (`evo.wt_offset` plus a
catch-all around the PSSM) and finished the held-out scoring there. The SCC-side
`WTNotInAlignment` fix below was dropped in favour of the laptop's.

`logs/score_heldout.log` (copied from the laptop) stops at 23:00 on 2026-11-29 on
`Kobori_2018_ribozyme` with `AssertionError: WT not found in a2m`. Assays run shortest first,
so `Kobori_2015_ribozyme_p4` and `_j12` never ran either. 7 of the 10 held-out score files exist.

- **Cause.** `PSSM` requires the WT to appear inside the RNAGym a2m query sequence. For all three
  Kobori held-out assays it does not.
- **Fix.** `evo.WTNotInAlignment` is raised instead, and `compute_scores.py` sets `pssm = NaN`
  for that assay, as it already does for assays with no alignment. `pssm` is not used anywhere
  in `final_eval.py` (it is not the primary score, a secondary score or a comparator), so no
  pre-registered quantity changes.
- The fix was checked with the WT sequences only. No held-out score or fitness value was looked
  at. The three remaining held-out assays are not scored yet; Ege is deciding which machine
  scores them.
- **To look at before the held-out run.** `logs/cm_heldout.log` shows Kobori_2018's CM deltas
  confined to [0.0, 0.1] for all 16,383 variants. The Pistol CM is probably not covering the
  mutated region. This is a score range, not a correlation, so it can be investigated without
  fitness data.

### 3. Item 1: probing-derived references — coverage and validation (development only)

Scripts: `scripts/probing_coverage.py` → `results/probing_coverage.csv`;
`scripts/probing_references.py` → `results/probing_references.csv` and
`data/processed/probing/` (per-position reactivities, s*, s_MFE and s_probe per assay). Data:
RNAGym `secondary_structure_prediction/` RMDB files, downloaded 2026-11-30 to
`data/raw/rnagym_2d/`.

**Coverage is thin.** WTs were matched against `RMDB_PDB.fasta` (559,524 records) by 12-mer
sharing ≥ 0.9. 9 of 31 have a near-identical record. Development: Roberts_hh, Roberts_tw,
Kobori_2016_osa, Soo_2021, McRae_5tu, McRae_t1. Held-out: Beck_2022, Roberts_cepeb3,
Roberts_HDV; these were not touched further. There is no tRNA, aptamer, Janzen, Zhang 2024 or
Peri match. As the plan anticipated, this becomes a validation experiment, not a replacement.

**What the matches actually are.**
- The McRae matches are PDB chains 8T2P_A/B (cryo-EM). RNAGym mixes PDB sequences into this
  FASTA, and they carry no reactivities. A PDB-derived reference would be possible but was not
  done.
- **Hammerhead:** 20 Eterna R74 constructs containing the exact WT, 1M7, 24 °C. One more was
  dropped for SNR < 1.
- **Twister:** one 2A3 construct (`P90LIB_2A3_0001.162`, SNR 1.45) contains both the
  Roberts_tw and the Kobori_osa WT.
- **Soo:** `L21RNA` is a mutate-and-map library (1 unmutated construct + 428 single mutants), and
  only the unmutated construct is used. It is DMS, so the data are used at A and C only. The
  L-21 ScaI ends differ from Soo's WT, which leaves data at 44% of WT positions.

**Method choices, fixed before any comparison with fitness.**
- Deigan pseudo-energies with m = 1.8, b = −0.6 kcal/mol (ViennaRNA `sc_add_SHAPE_deigan`).
- DMS uses the same functional form at A/C only. This is a choice; the parameters were not
  calibrated for DMS.
- Negative reactivities are set to 0, and reactivities are averaged over records.
- s_probe is a WT-only reference, never re-derived per variant.

**Context check.** Each full probed construct was folded with its own reactivities, and the
fraction of WT-window nucleotides that pair *outside* the window was measured: hammerhead 0.08,
Soo 0.04, Roberts_tw 0.15, Kobori_osa 0.24. The twister windows depend on their flanks, so they
are excluded from the conclusions.

- Concretely, Roberts_tw's WT is the osa WT minus its 5′ `CCGCCU`, which is the 5′ strand of P1.
  The 3′ `GGGGGCGG` is protected in the construct but cannot pair in the 48-nt WT, so the Rfam
  reference's AUROC of 0.40 there is an artifact.
- **Data note for every Roberts_2023_tw score:** RNAGym's WT for this assay lacks the 5′ strand
  of P1, so WT-only folding can never form P1. Not changed, since that would change the
  benchmark; to be disclosed.

**Validation on the two self-contained molecules.** The test asks whether the current Rfam
reference or the WT's unconstrained MFE better explains paired/unpaired status. It does not use
s_probe. CIs are 95% moving-block bootstraps over positions (block 10, 2000 resamples, seed 562).

| assay | AUROC s* (Rfam) | AUROC s_MFE | MFE − Rfam [95% CI] | Spearman(react, P_unp) | log10 P(s*)/P(s_MFE) | F1 s_probe–s* | F1 s_probe–s_MFE |
|---|---|---|---|---|---|---|---|
| Roberts_2023_hh (SHAPE) | 0.852 | 0.874 | +0.022 [−0.122, +0.052] | 0.807 | −4.4 | 0.90 | 0.83 |
| Soo_2021 (DMS) | 0.808 | 0.833 | +0.025 [−0.045, +0.100] | 0.631 | −43.7 | 0.62 | 0.94 |

**Reading.**
- On both reliable molecules, the Rfam reference and the WT MFE explain the probing data about
  equally well, and both CIs include 0.
- That holds on Soo even though the Rfam reference is 10⁻⁴⁴ less probable than the MFE under the
  energy model. Independent probing data therefore do **not** support the stronger reading of
  section 2 of 2026-11-29 ("Rfam references are wrong for these RNAs"). The supported statement
  is narrower: the Rfam references are implausible under the Turner model, and nucleotide-level
  probing cannot distinguish them from the MFE.
- Limitations: a paired/unpaired AUROC cannot see *which* partner a nucleotide pairs with; DMS
  covers A/C only; probing was at 24 °C in constructs with flanks, while folding is at 37 °C on
  the WT alone.
- F1(s_probe, s_MFE) = 0.94 on Soo is partly by construction. Deigan adds pseudo-energies to the
  same Turner model, and 56% of positions carry no data.

**Replacement deliverable: not run.** Only two molecules are reliable. The hammerhead's s_probe is
close to its Rfam s* (F1 0.90), and Soo's is close to its MFE (F1 0.94). Re-scoring S3 and
soft(γ) against s_probe would be a two-assay anecdote. Left for Ege to decide.

### 4. Soo_2021 full re-fold (development)

`compute_scores.py --split dev --assays Soo_2021_ribozyme --max-higher 0 --workers 30 --overwrite`
on SCC (30 workers, 67 min). This replaces the earlier 5,276-variant subsample, which predated
`bhatt`. 63,430 variants were scored: the registry's 64,019 minus the 589 with NaN fitness. There
were 47,419 structurally incompatible variants, `bhatt` is complete, and LM coverage is 1.0.

`scripts/final_eval.py --split dev` was then re-run (exploratory dev sanity check;
`results/final_eval_dev_fullsoo.csv`; see 7 below). The other 20 assays are unchanged, matching the previous output to
within 1e-7. Soo before → after:

| | n | bhatt | soft(0.5) | S3 | S1 | cm | Evo 2 (7B) | RNA-ERNIE | NT |
|---|---|---|---|---|---|---|---|---|---|
| before | 5,276 | — | 0.348 | 0.147 | −0.213 | — | 0.010 | 0.184 | 0.056 |
| after | 63,430 | **0.212** | 0.327 | 0.135 | −0.199 | −0.039 | −0.000 | 0.144 | 0.021 |

On the largest group I intron library, the ensemble scores carry signal (bhatt 0.212, 0.207
controlling for count; soft(0.5) 0.327) where the covariance model (−0.039) and Evo 2 (0.000)
carry none.

**All 21 dev assays are now complete.** Leaderboard macro: bhatt **0.234**, soft(0.5) 0.216,
RNA-ERNIE 0.205, NT 0.178, Evo 2 0.166, S3 0.146. cm reaches 0.332, but over 9 assays only.

- The pre-registered primary test passes on dev: bhatt − S1 = +0.239 [+0.198, +0.279];
  bhatt − S4 = +0.255 [+0.217, +0.292]; partial Spearman of bhatt given Evo 2 = +0.183
  [+0.147, +0.214], positive in 19 of 21 assays.
- **PREREG E-bis check:** with Soo included, the dev LM ranking is unchanged (RNA-ERNIE 0.2046,
  NT 0.1783, Evo 2 0.1659; nearest gap 0.026), as E-bis predicted. RNA-ERNIE stays the
  "best development LM" comparator.
- Still true, and to be reported: on ribozymes alone (17 assays, no type weighting), bhatt (0.147)
  sits level with soft(0.5) (0.149) and NT (0.161), and behind cm (0.289 on its 6 ribozymes).
  On tRNA, bhatt (0.282) trails RNA-ERNIE (0.416) and Evo 2 (0.387). The macro lead over
  RNA-ERNIE (+0.030) comes from the single dev aptamer (0.275 vs 0.068), which carries a third of
  the macro, plus a small ribozyme edge (0.147 vs 0.130).

### 5. Item 2: temperature sweep submitted (development only)

`physics.py` used a fixed RT at 37 °C. At any other folding temperature, every log-partition
quantity (S2, soft(γ)) would have been silently wrong, since ViennaRNA folds at
`RNA.cvar.temperature` but the code divided by RT at 37 °C. RT now follows the folding
temperature (`physics.rt()`).

`tests/test_temperature.py` checks log Z against brute-force enumeration of every structure at
25, 37 and 42 °C:
- It agrees exactly at 37 °C, and to within 0.02 elsewhere. The 0.02 comes from ViennaRNA itself:
  the partition function keeps rescaled energies in floating point while subopt rounds them to
  0.01 kcal/mol. At 42 °C the enumerated probabilities sum to 0.98266, and log of that is the
  full residual.
- The old 37 °C constant fails the same test by 0.06–0.16.

`compute_scores.py` gained `--temperature` and `--params {turner2004, andronescu2007}`.
Non-default models write to `data/processed/scores_T<T>[_<params>]/`, never to the main
directory. They refuse held-out assays unless `--allow-held-out-sensitivity` is passed, which
should happen only after the development choice is frozen and logged here.

Submitted 2026-11-30 00:28 on SCC: three array jobs (9024911, 9024912, 9024913), each over the
21 dev assays, all variants (`--max-higher 0`), 8 cores per task, at 25, 30 and 42 °C. 37 °C
already exists. The Andronescu 2007 run is optional and not submitted.

Smoke test before submission (Pitt_2010, 25 vs 37 °C, same 162 variants): Spearman between
temperatures is 0.97–0.99 per score (S1 0.988, S3 0.977, soft(1.0) 0.993, bhatt 0.973).
Temperature moves the scores, but only modestly.

### 6. Item 3 measured before building: the CM pairing distribution is a point mass

Item 3 proposes comparing the variant ensemble with P_CM, the pairing frequencies of sequences
sampled from the Rfam CM. Measured first with
`cmemit -a --outformat Pfam --seed 562 -N 2000` for the four dev families. The fraction of
samples in which each consensus pair is emitted as a pair (CM state MP, both columns present):

| family | consensus pairs | median | min | fraction of pairs > 0.9 |
|---|---|---|---|---|
| tRNA | 21 | 0.996 | 0.925 | 1.00 |
| Hammerhead_3 | 17 | 0.967 | 0.850 | 0.82 |
| Twister-P1 | 17 | 0.982 | 0.708 | 0.65 |
| Intron_gpI | 55 | 0.980 | 0.729 | 0.87 |

All samples share the CM's fixed consensus structure. The only variation is deletions, so P_CM is
a near point mass on the Rfam consensus mapped onto the WT. The proposed score then reduces to
(1/N) Σ_i sqrt(P_x(i in its consensus state)): S3 against the Rfam reference with a square root
inside. S3 is the score that does worst on Rfam assays (2026-11-29 section 5), for the reason in
2026-11-29 section 2. Building item 3 as specified would cost a re-fold of the 9 dev assays with
an Rfam family, to re-test a variant of a known-weak score.

**Decision (2026-11-30): item 3 dropped.** As specified it is S3 with a square root, so it cannot
answer its own question (does covariation-supported structure beat a single reference?). It is
reversible: if a non-degenerate covariation distribution is wanted later (e.g. pair frequencies
from the RNAGym/Rfam alignment's own sequences, which do vary, rather than CM samples, which do
not), that is a new item and gets its own entry here before any dev scores are computed. For the
paper: one sentence in Pitfalls/Alternatives, citing the table above.

Also fixed: `structures.INFERNAL_BIN` was hard-coded to the laptop path; it now uses the
`cmalign` on PATH.

### 7. Item 2 results: temperature sensitivity (development only, a robustness report)

`scripts/temperature_sensitivity.py`, writing `results/temperature_sensitivity.csv`. All 21 dev
assays, every variant, Turner 2004 at 25, 30, 37 and 42 °C (37 °C is the existing
`data/processed/scores`). Soo at 25 °C was re-run on scc-b24 because its cluster task (9024911.1,
node scc-wp2) ran at ~1 variant/s and would have hit the 12 h limit at ~60%.

Macro signed Spearman (RNAGym metric):

| score | 25 °C | 30 °C | 37 °C | 42 °C | range |
|---|---|---|---|---|---|
| **bhatt** | 0.219 | 0.226 | 0.234 | 0.238 | 0.019 |
| soft(0.5) | 0.215 | 0.217 | 0.216 | 0.215 | 0.001 |
| soft(1.0) | 0.211 | 0.210 | 0.208 | 0.206 | 0.005 |
| soft(2.0) | 0.194 | 0.191 | 0.188 | 0.185 | 0.008 |
| overlap | 0.158 | 0.167 | 0.179 | 0.186 | 0.028 |
| S3 | 0.128 | 0.136 | 0.146 | 0.151 | 0.023 |
| S1 / S4 | −0.011 / −0.027 | −0.008 / −0.024 | −0.005 / −0.021 | −0.001 / −0.013 | ≤ 0.014 |
| RNA-ERNIE, Evo 2 (temperature-free) | 0.205, 0.166 | | | | 0 |

- **The pre-registered primary test passes at every temperature** (within-type bootstrap):
  bhatt − S1 from +0.230 [+0.191, +0.269] at 25 °C to +0.239 [+0.196, +0.278] at 42 °C;
  bhatt − S4 from +0.245 to +0.255; partial Spearman given Evo 2 from +0.168 to +0.186, positive
  in 19/21 assays at every temperature.
- **Per assay, bhatt moves by 0.024 at the median and 0.077 at most** (Soo: 0.264 at 25 °C to
  0.188 at 42 °C). bhatt changes sign on no assay. Other scores cross zero on 1–3 assays each
  (soft(1.0) 2, overlap 2, S2 3, S3 1), always where |ρ| ≤ 0.07 at every temperature, mostly the
  Janzen libraries. (Corrected 2026-11-30 12:15: an earlier version said no score changed sign.)
  The direction is not consistent: bhatt
  rises with temperature on 13 assays and falls on 8 (e.g. Guy tRNA +0.055, OR4K15 +0.049;
  Soo −0.077, Janzen fam2.2 −0.045, Roberts hammerhead −0.043).
- **The scores themselves barely move.** Variant-level Spearman between a score at T and at 37 °C,
  median over assays [minimum]: 25 °C bhatt 0.979 [0.923], soft(1.0) 0.995 [0.983], S3 0.977
  [0.931]; at 30 and 42 °C every score is ≥ 0.99 at the median.
- The reference-free scores (bhatt, overlap, S3) drift up slightly with temperature at the macro
  level, the soft scores drift down, both by ≤ 0.028.

**Decision: none.** Option (b) of the plan (freeze one global temperature on dev, apply to
held-out) is moot: section 12 already evaluated held-out at the pre-registered 37 °C. This is
reported as option (a), a robustness statement: the conclusions do not depend on the 37 °C choice
within 25–42 °C. Running the sweep on held-out would be a post-hoc sensitivity analysis, allowed
only with `--allow-held-out-sensitivity`, and only if Ege decides to.

Andronescu 2007 parameters (the plan's optional run; the proposal promised "alternative ... energy
parameters"): smoke test on Pitt shows the parameter set moves the scores far more than temperature
does (variant-level Spearman vs Turner: S1 0.79, bhatt 0.70, soft(1.0) 0.90). Full results in 9.

### 8. Dev evaluation with the full Soo, and code merged after the copy

The laptop's `results/final_eval_dev.csv` and `results/final_eval_dev_sanity.csv` both still use
the old Soo file (5,276 variants, no bhatt column, so Soo was missing from every bhatt number on
dev). Re-run on SCC with the full Soo and the laptop's current `final_eval.py` (with the
Amendment 2 cluster bootstrap): `results/final_eval_dev_fullsoo.csv`,
`results/final_eval_dev_fullsoo_output.txt`. On dev, all three primary criteria pass under the
cluster bootstrap too: bhatt − S1 +0.239 [cluster +0.137, +0.311], bhatt − S4 +0.255
[+0.139, +0.337], partial given Evo 2 +0.183 [+0.078, +0.230]. Ribozymes only (17 assays):
bhatt − cm −0.119, cluster CI [−0.370, +0.026], 1/6 wins, the same direction as section 12.3.

Code re-applied on top of the laptop's versions (the laptop's own changes kept):
- `physics.rt()`: 1/RT follows `RNA.cvar.temperature`. Identical to the old constant at 37 °C
  (`tests/test_temperature.py::test_rt_default_is_37`), so section 12 is unaffected.
- `compute_scores.py`: `--temperature`, `--params`, `--allow-held-out-sensitivity`, output to
  `scores_T<T>[_<params>]/`. The laptop's PSSM handling is kept as is.
- `structures.INFERNAL_BIN`: the `cmalign` on PATH, falling back to the laptop path.
- Checks: 23/23 tests pass, and Pitt under Andronescu reproduces the pre-copy output exactly.

### 9. Item 2 results: Turner 2004 vs Andronescu 2007 at 37 °C (development only)

`python scripts/temperature_sensitivity.py --sweep params` (the script now takes
`--sweep temperature|params`; the temperature numbers in 7 reproduce exactly), writing
`results/params_sensitivity.csv`. All 21 dev assays, every variant; scores in
`data/processed/scores_T37_andronescu2007/`, run on scc-b24 10:50–12:05
(`logs/scc/andronescu_dev.log`).

The parameter set matters far more than temperature. The pre-registered Turner 2004 is better for
bhatt and the soft scores; Andronescu is slightly better for overlap and S3:

| score | Turner 2004 | Andronescu 2007 | ribozymes (17): Turner → Andronescu |
|---|---|---|---|
| **bhatt** | **0.234** | 0.220 | 0.147 → 0.118 |
| soft(0.5) | 0.216 | 0.183 | 0.149 → 0.129 |
| soft(1.0) | 0.208 | 0.182 | 0.147 → 0.132 |
| soft(2.0) | 0.188 | 0.178 | 0.137 → 0.124 |
| overlap | 0.179 | 0.189 | 0.108 → 0.073 |
| S3 | 0.146 | 0.157 | 0.075 → 0.065 |
| S1 / S4 | −0.005 / −0.021 | +0.030 / +0.007 | −0.047 / −0.054 → −0.043 / −0.052 |

(macro signed Spearman; RNA-ERNIE 0.205, Evo 2 0.166 for scale)

- **The primary test still passes under Andronescu**, by less: bhatt − S1 +0.190 [+0.149, +0.226],
  bhatt − S4 +0.213 [+0.174, +0.249], partial given Evo 2 +0.167 [+0.129, +0.201], positive in
  16/21 (19/21 under Turner).
- **The scores themselves change a lot.** Variant-level Spearman against Turner, median [min]:
  bhatt 0.785 [0.537], overlap 0.757 [0.206], S3 0.836 [0.554], soft(1.0) 0.958 [0.896]. The soft
  scores are the most parameter-robust, the reference-free ones the least. Plausibly because the
  soft score's reward for agreeing with s* outweighs the energy differences between the parameter
  sets, while bhatt and overlap depend on the whole ensemble; not tested.
- **bhatt changes sign on 3 small assays** (Janzen fam1B.1 0.085 → −0.077, Janzen fam2.2
  0.114 → −0.067, Pitt 0.069 → −0.052; 1,953, 1,953 and 162 variants). Per-assay range: median
  0.035, max 0.180. The largest gain under Andronescu is OR4K15 (0.254 → 0.365).

**Decision: none, and none is possible.** The pre-registered model (Turner 2004, 37 °C) is what
section 12 evaluated, and it is the better model for the primary score here. For the report: the headline primary
result (reshaping beats destabilisation) holds under both parameter sets and across 25–42 °C, but
the size of the per-assay correlations depends on the energy parameters (variant-level agreement
~0.8 for bhatt), so per-assay numbers should not be over-read.


### 10. Aim 2 on all 21 dev assays, and a flaw in how position-level CV scored unseen positions (development only)

`python scripts/run_spikeslab.py --split dev --score bhatt --workers 21` (all 21 dev assays; before
today it had been run on only 4). 9 min on scc-b24. `results/spikeslab_summary.csv`,
`results/spikeslab/<assay>.json`, `logs/scc/spikeslab_dev.log`.

**The flaw.** In position-level CV, a test position was never seen in training, so its effect β_p
is unknown. The code plugged in the prior *mean* (β_p = 0). That drops the prior variance τ² from
the predictive density: every model with position effects (full, site_only, additive) becomes
overconfident at exactly the positions it knows nothing about. The fold-only model has no β and is
unaffected, so the comparison was biased in its favour. The model's actual predictive density
integrates over the prior:

    p(y | z) = ∫ N(y; h(φ_known + u), σ²) N(u; 0, k τ²) du    (k = number of active unseen positions)

This is now `spikeslab.predict_integrated` (Gauss–Hermite, 40 nodes), switched on with
`run_spikeslab.py --unseen integrate`. The default is unchanged (`plugin`). New tests in
`tests/test_spikeslab.py` (11/11 pass):
- it equals the plug-in when no position is unseen;
- it matches a 200,000-draw Monte Carlo average over β and z to within 0.02 nats per variant;
- it cannot change the fold-only model.

Run: `--schemes position --unseen integrate`, 6 min, `results/spikeslab_summary_integrate.csv`,
`results/spikeslab_integrate/`.

**Results, per-variant held-out log predictive density, full model minus comparator; median over
21 dev assays, bootstrap-over-assays 95% CI, wins:**

| CV scheme, unseen rule | vs site_only (Amendment 1 G.1, the primary test) | vs better switch-off (original C1) | vs ensemble_only |
|---|---|---|---|
| variant | +0.031 [+0.017, +0.053], 20/21 | +0.031 [+0.011, +0.053], 19/21 | +0.339, 20/21 |
| position, plug-in (as pre-registered code) | +0.056 [+0.002, +0.146], 15/21 | −0.123 [−0.217, −0.093], 2/21 | −0.123, 3/21 |
| position, integrated (the model's predictive) | +0.056 [+0.005, +0.075], 16/21 | −0.013 [−0.018, +0.005], 9/21 | +0.001, 12/21 |

What this says:
- **The G.1 primary test passes on dev under either rule.** The folding ensemble predicts the
  effect of mutating a never-seen nucleotide better than position effects alone.
- **The plug-in made position effects look harmful at unseen positions.** Peri −3.39 vs
  fold-only −1.68; Kobori tw −3.06 vs −1.46. Integrated, these become −1.91 and −1.81, and full
  vs fold-only is a tie (12/21). The earlier "fold-only beats full on 18/21" was the plug-in, not
  the model.
- **At unseen positions the full model can only predict through αS**, so it can at best tie the
  fold-only model, and it does. The position effects help only where the position was seen
  (variant CV, +0.34 over fold-only). Read the right way round, this supports the hypothesis:
  what transfers to new nucleotides is the fold.

**Fold share of explained latent variance (additive fit, π = 1):** median 0.065 over dev. This is a
*lower bound* on fold-mediated effects. A position effect β_p absorbs everything constant at
position p, including fold effects that do not vary between the three substitutions there, so the
fold term only gets credit for within-position and double-mutant variation. Report it as such.

Two degenerate fits to flag, not drop:
- `Pitt_2010` has singles only, and α hits its bound of 10.
- `Domingo_2018` keeps 101 variants after the ≤ 2-substitution filter, and fold share is 1.0.

Neither can identify α against position effects.

**Open before any held-out Aim 2 run (Ege's decision, to be written as Amendment 3):**
1. The original C1 ("vs the better switch-off") and Amendment 1 G.1 ("vs site_only") name
   different comparators. G.1 calls itself the primary test, so it supersedes C1 as primary; C1
   would be reported as secondary.
2. The unseen-position rule: plug-in, as coded when G was written, or integrated, the model's
   actual predictive. Recommendation: integrated as primary, plug-in reported alongside. The choice
   is being made on dev, before held-out, and both are reported.
3. C2 (doubles and rescue) and C3 (glmS "site calls") were written for MechMix. Amendment 1 G
   replaced it with this model and replaced binary calls with a β_p ranking. Before running, fix:
   which model's predicted epistasis C2 uses, and C3's test statistic (e.g. a one-sided
   Mann–Whitney of |β_p| for GlcN6P-contact vs other positions, which is how G.3 phrases it).

---

## 14. Aims 2 and 3: the one-shot held-out run (2026-11-30, PREREG Amendment 3)

Ege approved the Amendment 3 decisions on 2026-11-30 ("go with your recommendation"). The
amendment was committed before any Aim 2/3 quantity existed on held-out (git `fab0678`), then run
once, in the order it fixes:

    python scripts/run_spikeslab.py --split held-out --score bhatt --workers 10
    python scripts/run_spikeslab.py --split held-out --score bhatt --workers 10 --schemes position --unseen integrate
    python scripts/aim23_tests.py --split held-out --workers 10 --one-shot

Outputs: `results/aim23_held-out.json`, `results/aim23_held-out_{g1,gate,c2}.csv`,
`results/spikeslab_summary_held-out{,_integrate}.csv`, `logs/scc/aim23_heldout.log`. Development
counterparts: `results/aim23_dev.*` (PREREG Amendment 3 N).

### 14.1 Aim 2 primary test (G.1, position-level CV, integrated predictive): FAILS

Per-variant held-out log predictive density, full − comparator, over 10 held-out assays:

| test | median | assay CI | family-group CI | wins | Wilcoxon p | verdict |
|---|---|---|---|---|---|---|
| **G.1 vs site_only, integrated (primary)** | **+0.030** | [−0.012, +0.083] | **[−0.025, +0.049]** | 7/10 | 0.28 | **fail** |
| G.1, plug-in | +0.035 | [−0.156, +0.105] | [−0.034, +0.105] | 6/10 | 0.92 | fail |
| C1 vs better switch-off, integrated | +0.030 | [−0.059, +0.070] | [−0.123, +0.049] | 7/10 | 0.49 | fail |
| C1, plug-in | −0.168 | [−0.322, −0.063] | [−0.277, +0.006] | 1/10 | 0.004 | fail |
| full vs ensemble_only, integrated | +0.057 | [−0.029, +0.087] | [−0.123, +0.062] | 7/10 | 0.32 | — |
| G.1, **variant-level** CV | +0.016 | [+0.008, +0.035] | [+0.001, +0.053] | **10/10** | 0.002 | passes |

**Reading.** The direction is the same as on development (+0.030 vs dev +0.056; 7/10 vs 16/21),
but on 10 held-out assays in 5 family groups the interval includes zero. The pre-registered claim —
that the folding score predicts what happens at a never-mutated nucleotide better than position
effects alone — is **not established on held-out**. Where some substitutions at a position were
seen (variant-level CV), adding the fold to position effects helps on every held-out assay
(10/10), and that interval excludes zero. Fold share of explained latent variance: median 0.042
(dev 0.065), a lower bound as before.

### 14.2 Identifiability gate: 7/10

Fails: `Kobori_2015_j12` (AUROC undefined; 66 variants), `Kobori_2015_p4` (0.67), `Tome_2014_GFP`
(0.57) — the three smallest libraries. `Andreasson_2020` passes (0.977), so C3 is interpretable.

### 14.3 C2, doubles and rescue: FAILS (one of three parts)

| assay | α̂ (singles) | ε Spearman, model | ε Spearman, Evo 2 | rescues | rescue AUROC model | Evo 2 | pair-restoring | distal |
|---|---|---|---|---|---|---|---|---|
| Andreasson_2020 | 0.14 | **0.213** | 0.181 | 17 | 0.484 | 0.561 | — | 0.420 |
| Beck_2022 | 10.0 | −0.043 | −0.054 | 27 | 0.572 | 0.571 | 0.713 | 0.459 |
| Roberts_2023_cepeb3 | 10.0 | −0.056 | −0.048 | 24 | 0.565 | 0.546 | 0.809 | 0.418 |
| Roberts_2023_HDV | 0.11 | **0.145** | −0.007 | 41 | 0.529 | 0.606 | 0.548 | 0.511 |
| Roberts_2023_hp | 9.61 | **0.180** | −0.047 | 127 | 0.676 | 0.549 | 0.962 | 0.657 |
| Zhang_2020_cpeb3 | 10.0 | **0.065** | −0.039 | 22 | 0.573 | 0.427 | — | 0.589 |

- ε Spearman > 0 in **4/6** (needs 4): passes.
- Beats Evo 2 in **5/6** (needs 4): passes.
- Median rescue AUROC **0.568** (needs > 0.6; Evo 2 0.555): **fails**.

So C2 fails as pre-registered. Two things stand out and are reported as findings, not rescues of
the criterion: the fold-predicted interaction ranks measured epistasis better than Evo 2's on five
of six assays, and **pair-restoring rescues are recognised well (0.71, 0.81, 0.96 where there are
≥ 3 of them) while distal rescues are at chance (median 0.485)** — the same split recorded on
development in Amendment 1 I. Most measured rescues are distal, which is why the overall AUROC
misses. α̂ from singles sits at its bound (10) on 4 of 6 assays, as on development: the singles
alone pin down the sign of the fold term but not its size.

### 14.4 C3, glmS ligand contacts: PASSES

`Andreasson_2020_ribozyme`, full model, |q_p β_p| at the 7 residues within 4 Å of GlcN6P (PDB
2Z75) vs the 57 other observed positions: one-sided Mann–Whitney **p = 0.0026, AUROC 0.81**;
median effect 0.93 vs 0.16. The signed version (more harmful than the fold predicts) gives the
same p. The ligand-contact nucleotides are exactly where mutations hurt beyond what the folding
ensemble explains — the "functional-site disruption" mechanism of PROJECT.md, recovered from the
data by the model's beyond-fold term without any site label being used in the fit.

### 14.5 Summary for the report

| pre-registered test | held-out verdict |
|---|---|
| Zero-shot primary (bhatt beats stability; section 12) | **passes** |
| Aim 2 G.1 (fold predicts unseen positions beyond position effects) | fails (+0.030, CI includes 0; direction as on dev) |
| Aim 2, variant-level CV (secondary) | passes, 10/10 |
| Aim 3 C2 (epistasis and rescue) | fails on rescue AUROC (0.568); epistasis parts pass; pair-restoring rescue strong, distal at chance |
| Aim 3 C3 (glmS ligand contacts are beyond-fold) | **passes**, p = 0.0026 |

## 15. Combined model on held-out, the 31-assay number, and Approach 3 on dev (2026-11-30, evening)

Ege OK'd three runs (19:00): (1) the Amendment 4 combined model on held-out, once; (2) the
exploratory 31-assay leaderboard numbers; (3) Approach 3 on held-out once frozen. All three are
**post-hoc** (designed after the zero-shot held-out run of §12).

### 15.1 Amendment 4, held-out (`scripts/eval_combined.py --split held-out --one-shot`; `logs/scc/eval_combined_heldout.log`)

Nine held-out ribozymes, family-group cluster bootstrap (B = 5000, seed 562):

| comparison | mean diff | cluster 95% CI | wins | Wilcoxon p |
|---|---|---|---|---|
| poe_equal − RNA-ERNIE | +0.181 | [+0.058, +0.262] | 8/9 | 0.012 |
| poe_equal − Evo 2 (7B) | +0.306 | [−0.033, +0.403] | 8/9 | 0.020 |
| poe_equal − bhatt | +0.102 | [+0.087, +0.140] | 7/9 | 0.020 |
| poe_equal − cm | +0.031 | [−0.092, +0.072] | 2/9 | 0.57 |

**Primary (both CIs must exclude 0): fails.** The difference from Evo 2 is large, but the family-group
bootstrap has only four ribozyme groups, and with one group it reaches below 0. Count-controlled:
poe_equal − cm is **−0.030 [−0.134, −0.002]**, so on held-out ribozymes the covariance model alone is
at least as good where it exists. The combination is what rescues the two Kobori 2015 assays,
where cm is poor (0.12, −0.13) and bhatt is strong (0.45, 0.48). Held-out ribozyme means: poe_equal
0.322, cm 0.291, bhatt 0.221, RNA-ERNIE 0.141, Evo 2 0.016.

### 15.2 Exploratory: all 31 assays beside the RNAGym leaderboard (`logs/scc/eval_combined_all.log`, `final_eval_all.log`)

| model | Ribozyme (26) | tRNA (3) | Aptamer (2) | macro |
|---|---|---|---|---|
| **FOLD-FIT poe_equal** | 0.251 | 0.466 | 0.078 | **0.265** |
| Evo 2 40B (published best) | 0.108 | 0.431 | 0.097 | 0.212 |
| RNA-ERNIE | 0.134 | 0.416 | 0.031 | 0.194 |
| Evo 2 7B | 0.065 | 0.387 | 0.119 | 0.190 |
| FOLD-FIT bhatt | 0.172 | 0.282 | 0.109 | 0.1875 |

Exploratory by PROJECT.md rule 1: the three components were chosen on the 21 dev assays included
here. poe_equal itself has no fitted parameter. cm alone has a macro of 0.332, but it scores only 18
of 31 assays (no CM hit for Janzen, McRae, Pitt, Tome and Zhang 2024), so it is not comparable.
The combination degrades gracefully to (bhatt, RNA-ERNIE) on those assays.

### 15.3 Approach 3 on dev: the learned energetics do not transfer (`scripts/eval_energetics.py --split dev`)

MAP on all 21 dev assays (`configs/energetics.json`): −log posterior falls from −305.3 at Turner
(γ = 1) to −321.5. This is in-sample. The honest estimate comes from ten leave-one-family-group-out
fits (SGE 9036057), each scoring its left-out group's assays. 20/21 assays are scored (Soo_2021 is
still running):

- soft_learned − soft_turner (θ = 0, same γ), 16 ribozymes: **−0.016 [−0.061, +0.007], wins 6/16**;
  all 20 assays −0.014, wins 7/20.
- poe_learned (soft_learned in place of bhatt) − poe_equal: −0.021 [−0.053, +0.002].
- **Identifiability:** only three combinations of the seven θ enter the likelihood (derivations §11).
  The effective pair corrections are consistent in sign across the ten LOGO fits:
  AU_eff +0.56 ± 0.22, CG_eff −0.49 ± 0.27, GU_eff +0.62 ± 0.27 kcal/mol per pair (mean ± SD across
  folds; all-dev fit +0.70, −0.76, +0.50). The data consistently ask for stronger CG and weaker
  AU/GU pairs than Turner 2004, but this sharpening of the GC-rich fold does not improve
  prediction on unseen families. By APPROACHES.md, this is the "no improvement → the remaining
  errors are not energetic" outcome, consistent with Aim 2/3 locating unexplained effects at
  functional sites (§14.4).

Frozen in PREREG Amendment 5 (predicted held-out outcome: fail). The held-out job (SGE 9038044,
`scripts/scc/energetics_heldout.sh`) scores and evaluates once. Its result goes in §15.4.

## 16. An out-of-fold leaderboard number: the honest macro does not beat Evo 2 40B (2026-11-30, Amendment 6)

Amendment 4 S reported an exploratory 31-assay macro of 0.2650 for `poe_equal`, above the best
published model (Evo 2 40B, 0.2120). That number let the three components be chosen on the 21
development assays, which are among the 31. Amendment 6 removes that: nothing predicting an assay
has seen that assay's RNA family. Expert pool fixed with no hand-picking — `bhatt`, `cm` and all
six RNAGym language models, `lm_evo1` and `lm_GenSLM` included.

### 16.1 Subset selection out of fold (section Z): macro 0.1997

`scripts/leaderboard.py --split all`: 255 subsets x {equal, unsupervised per-assay factor analysis},
nested leave-one-family-group-out over 15 family groups.

| type | assays | out-of-fold | best published |
|---|---|---|---|
| Ribozyme | 26 | **+0.2321** | 0.1343 (RNA-ERNIE), 0.1081 (Evo 2 40B) |
| tRNA | 3 | **+0.4319** | 0.4310 (Evo 2 40B) |
| Aptamer | 2 | **−0.0650** | 0.0970 (Evo 2 40B) |
| **macro** | 31 | **0.1997** | **0.2120** (Evo 2 40B) |

**It does not beat the state of the art on the macro, and the reason is instructive.** The macro
weights the three types equally, so two aptamer assays carry a third of it. Each aptamer is its own
family group, so holding one out leaves one aptamer and an inner objective dominated by 26
ribozymes; the selection then picks a ribozyme-shaped model and gets −0.159 on `Tome_2014_GFP`,
worse than `bhatt` alone (−0.057) and than the eight-expert equal product (+0.047). On
`Tome_2014_NELFE` it gets +0.029 where `bhatt` alone gets +0.274. This is selection variance, not a
property of the evidence: a hard argmax over 510 candidates estimated from 15 groups.

Two models that need no benchmark data at all to specify, for reference (all 31 assays, no folds,
no fitting): the eight-expert equal product gives macro 0.2345, and the same pool with unsupervised
per-assay factor-analysis weights gives 0.1968.

### 16.2 What stands up: ribozymes, 26 of the 31 assays

Out of fold, on the largest and hardest category, FOLD-FIT is **+0.2321 against 0.1081** for Evo 2
40B and 0.1343 for the best published language model — roughly double, with no family seen. This is
the claim the paper can make cleanly. tRNA matches the published best (0.4319 vs 0.4310) on three
assays in one family.

### 16.3 Bug found while building this (both now covered by tests)

1. **Negative factor loadings.** One-factor analysis is identified only up to the sign of the latent
   factor. With the folding score nearly uncorrelated with the language models, EM gave `lm_NT` a
   loading of −1.56 on `Janzen_2022_fam22`; the product-of-experts weights then summed to a negative
   number and the posterior mean came out NaN. Every expert here is signed so higher = fitter, so
   loadings are now constrained a_k >= 0 (projected EM = MAP with a positive-support prior), and an
   uninformative expert falls out at a_k = 0. Derivations §14.
2. **Coverage-biased selection.** `cm` scores only 18 of 31 assays (no Rfam family for the
   in-vitro-selected ribozymes) and its macro over those 18 is 0.332, higher than any model that
   covers everything. The inner objective was comparing candidates on different assay sets and so
   selected `cm` alone, which then failed on a third of the benchmark. Candidates must now score
   every assay.

### 16.4 Next: partial pooling instead of selection (section AA)

The hierarchical model of APPROACHES.md Approach 1 — global expert weights with RNA-type deviations
shrunk toward them, MAP with lambda chosen out of fold — makes no hard choice, so a type with
almost no training data falls back to the global model instead of another type's. Nested out-of-fold
on development: macro **0.2853** (Aptamer 0.1874, recovered), +0.119 vs Evo 2 7B and +0.081 vs
RNA-ERNIE with cluster CIs excluding 0. The 31-assay run is pending Ege's permission; whatever it
gives is what the paper reports.

## 15.4 Approach 3 on held-out: the learned energetics make it worse (Amendment 5 V, one-shot)

Scored and evaluated once by batch job 9038044 with the frozen `configs/energetics.json`
(sha256 0725c3b8…), 10 held-out assays, nothing refitted. Nine ribozymes, family-group cluster
bootstrap (B = 5000, seed 562):

| comparison | mean diff | cluster 95% CI | wins | Wilcoxon p |
|---|---|---|---|---|
| **soft_learned − soft_turner (the switch-off, primary)** | **−0.0464** | **[−0.0545, −0.0199]** | **1/9** | 0.027 |
| soft_learned − soft_1.0 (Foundation, γ = 1) | −0.0814 | [−0.1029, −0.0150] | 1/9 | 0.008 |
| soft_learned − bhatt | +0.0513 | [−0.0673, +0.1293] | 6/9 | 0.20 |
| soft_learned − RNA-ERNIE | +0.1308 | [+0.0070, +0.1671] | 8/9 | 0.008 |
| soft_learned − Evo 2 (7B) | +0.2558 | [−0.1021, +0.3580] | 7/9 | 0.039 |

**The primary test fails, and it fails in the opposite direction:** the learned corrections do not
merely fail to transfer, they actively hurt, losing to their own θ = 0 switch-off on 8 of 9 assays
with an interval clear of zero. Count-controlled, 0 of 9. Amendment 5 U predicted a failure from the
development estimate (−0.016); held-out is three times larger. Substituting the learned score into
the combination is neutral (poe_learned − poe_equal +0.009, CI includes 0).

Completed development and full-benchmark tables (the leave-one-family-group-out array finished, so
all 21 development assays are now scored out of fold; `logs/scc/eval_energetics_{dev,all}.log`):

| ribozyme mean | dev (16, LOGO) | held-out (9, frozen) | all 31 |
|---|---|---|---|
| soft_learned | 0.131 | 0.272 | 0.180 |
| soft_turner (θ = 0, same γ̂) | 0.147 | 0.319 | 0.206 |
| soft_1.0 (Foundation) | 0.147 | **0.354** | 0.219 |
| bhatt (pre-registered primary) | 0.147 | 0.221 | 0.172 |

**Interpretation.** The three identifiable effective corrections (Amendment 5 T: CG stronger by
0.76, AU weaker by 0.70, GU weaker by 0.50 kcal/mol per pair) raise the in-sample posterior
substantially (−305.3 → −321.5) and are consistent in sign across all ten leave-one-out fits, so
the mutational-scan likelihood really does prefer them. They still damage ranking on unseen
families. Sharpening the ensemble toward the GC-rich fold makes the functional state more probable
for almost every variant at once, which compresses exactly the differences between variants that
the Spearman reads. This is the branch APPROACHES.md names: *no improvement → the remaining errors
are not energetic*, and it agrees with Aims 2 and 3 (§14), where the unexplained signal sat at
ligand-contact nucleotides rather than in the energy model. Approach 3 is reported as a negative
result with its mechanism, which is what the hypothesis test was for.

**A finding we are not acting on.** On held-out ribozymes the best single folding score is
`soft_1.0` (0.354), ahead of the pre-registered primary `bhatt` (0.221); on development they were
indistinguishable (0.147 each), which is why `bhatt` was chosen. Switching the primary now would be
selection informed by held-out data, so the primary stays `bhatt` and this is recorded as an
observation for future work, not a result.

## 17. Beating the published leaderboard out of fold: macro 0.2444 (2026-11-30, Amendment 6 AB)

`scripts/hier_leaderboard.py --split all --workers 28`. The hierarchical product of experts of
APPROACHES.md Approach 1: all eight experts, global weights with RNA-type deviations shrunk toward
them, MAP with lambda chosen in an inner leave-one-family-group-out loop, nested
leave-one-family-group-out for the predictions. Every assay is predicted by a model fitted and
tuned without its RNA family.

| type | assays | FOLD-FIT out-of-fold | Evo 2 40B | best published LM |
|---|---|---|---|---|
| Ribozyme | 26 | **0.2452** | 0.1081 | 0.1343 (RNA-ERNIE) |
| tRNA | 3 | **0.4725** | 0.4310 | 0.4161 (RNA-ERNIE) |
| Aptamer | 2 | 0.0155 | 0.0970 | 0.1192 (Evo 2 7B) |
| **macro** | 31 | **0.2444** | **0.2120** | 0.1937 |

Count-controlled macro 0.1573. Against the comparators we hold per assay: +0.054 vs Evo 2 7B
(Wilcoxon p 0.0006), +0.051 vs RNA-ERNIE (p 0.0039), +0.057 vs `bhatt` alone (p 0.0062), wins on
23–24 of 31 assays; **every family-group cluster interval includes zero** (15 groups is few), and by
Amendment 2 H-bis the cluster interval is the one we interpret. There are no published per-assay
values for Evo 2 40B, so the +0.0324 margin over it is a point estimate with no interval at all.

### 17.1 The hierarchy finds no RNA-type-specific weighting

lambda = 0.01 in 14 of the 15 folds, so the type deviations are shrunk to ~0 and all three types end
up with the same weights:

| cm | bhatt | RNA-ERNIE | NT | Evo 2 | evo1.5 | GenSLM | evo1 |
|---|---|---|---|---|---|---|---|
| 0.224 | 0.126 | 0.091 | 0.089 | 0.030 | 0.006 | −0.015 | −0.038 |

This is a **negative result for Approach 1's stated novelty**: partial pooling was introduced so that
each RNA class could weight physical, evolutionary and language-model evidence differently, and the
data do not support any such difference — one global weighting fits all three types. What partial
pooling did buy is robustness, which is why it exists in the final model: the hard-selection version
of section Z scored −0.065 on the aptamers and 0.1997 overall, below the published best, purely from
the variance of choosing among 510 candidates with 15 groups. Shrinkage instead of selection moved
the macro from 0.1997 to 0.2444 without changing the evidence available.

The ordering of the weights is the substantive finding, and it is the project's thesis in one row:
evolutionary constraint first, **the folding ensemble second and well clear of every language
model**, with Evo 2 near zero and the two weakest language models slightly negative. A reader who
believes language models already capture RNA structure has to explain why a folding score gets four
times Evo 2's weight when both are offered to the same fit.

### 17.2 What this number is and is not

It is exploratory under PROJECT.md rule 1: the held-out component scores had been seen before
Amendment 6 was written, so this is not a pre-registered confirmatory test, and the pre-registered
verdicts (§12, §14, §15.1, §15.4) stand exactly as recorded — four of the seven failed. It is also
not a leaderboard submission: it is the leaderboard's metric computed by us on the same 31 assays.
What it is: the best macro on those assays among all models compared here, obtained with a model
that never saw the family of the assay it predicts, built entirely from probability — a Boltzmann
folding ensemble, a covariance model, precomputed language-model likelihood ratios, and a product
of Gaussian experts with a Gaussian prior fitted by MAP.

### 17.3 How far the macro claim actually goes (Amendment 6 AC)

`scripts/macro_ci.py results/hier_oof_all.csv` (20000 cluster resamples, seed 562):

| statistic | value | 95% CI | published | resolved? |
|---|---|---|---|---|
| macro, groups pooled | 0.2444 | [0.0437, 0.3691] | 0.2120 | no (53.5% exceed) |
| macro, groups within type | 0.2444 | [0.1727, 0.3108] | 0.2120 | no (74.5% exceed) |
| macro, count-controlled | 0.1573 | [0.1276, 0.1821] | — | — |
| **ribozymes (26 assays)** | **0.2452** | **[0.1423, 0.3156]** | **0.1081** | **yes (99.3% exceed)** |

The pooled interval is absurdly wide for a reason worth putting in the paper: RNAGym's macro is the
mean of three type means computed from 26, 3 and 2 assays spread over 12, 1 and 2 family groups. A
pooled cluster resample can drop the only tRNA family, which turns the macro into a two-type
average and injects variance that has nothing to do with the model. Resampling groups *within* type
fixes that and gives [0.1727, 0.3108] — still spanning 0.2120.

**So the honest statement is: our macro point estimate (0.2444) is the highest among all models
compared here and exceeds the best published model (0.2120), but the comparison is not resolved at
95% confidence.** What is resolved, decisively, is ribozymes: 26 of the 31 assays, more than double
the published best, interval clear of it. The unresolved part is traceable to two aptamer assays in
two family groups carrying a third of the metric; with that composition no method can resolve the
macro, ours included, which is itself a finding about the benchmark's headline number.

### 17.4 A refinement the development set rejected (Amendment 6 AD)

Thirteen of the 31 assays have no Rfam family and so no covariance-model score, and in the
hierarchical fit a missing expert contributes zero — meaning the relative weights of the remaining
experts come from a fit in which `cm` was present and absorbing shared signal. Conditioning the
weights on which evidence an assay actually has is the textbook remedy, so deviations indexed by
availability pattern were added, with their prior width chosen out of fold.

Development out-of-fold macro **0.2820** against **0.2853** without them. Rejected on development
and not run on the full benchmark: design decisions are made on the development set, so a
refinement that does not help there is not carried forward regardless of what it might have scored
on the 31. The code path is kept, tested against a dense reference fit, and off by default.

This is the discipline the whole pre-registration exists to enforce, and it is worth stating
plainly: it would have been easy to run this on all 31 and keep it if the number came out above
0.2444. That is model selection on the test set wearing the costume of a principled fix.

### 17.5 Two more refinements, both rejected on development (Amendments 6 AE, AF)

`tau` (the prior width on the global expert weights) had been inherited as 1.0 while `lambda` was
chosen out of fold. Adding it to the same inner selection gives dev macro **0.2834 vs 0.2853** —
rejected, and informative: the inner loop prefers tau = 0.3 in 9 of 10 folds, so hyperparameter
selection estimated from 10 family groups overshrinks. That is the same overfitting Amendment 6 was
written to remove, reappearing one level down.

**Verification that makes the comparison legitimate:** RNAGym's reference sheet has 70 assays, of
which exactly 31 are in the three ncRNA leaderboard categories (26 Ribozyme, 3 tRNA, 2 Aptamer).
Our scored set is exactly those 31 — nothing missing, nothing extra. So our macro and the published
macro are computed over the same assays, and the two-assay Aptamer category that destabilises the
metric (§17.3) is the benchmark's own composition.

**Final model: unchanged.** Amendment 6 AA, out-of-fold macro 0.2444 [0.1727, 0.3108], ribozymes
0.2452 [0.1423, 0.3156]. Four principled extensions were tried after it — pattern-conditional
weights, tau tuning, a Potts expert, and per-assay unsupervised weighting — and all four were
declined on development-set evidence or on the plan's own eligibility criterion. The model is where
the honest evidence leaves it.

## 18. The pipeline null, as PROJECT.md requires (2026-11-30, 22:20)

PROJECT.md's correctness checklist asks for a permutation test of at least 1000 shuffles per assay
as a *pipeline* null — the point is not a p-value for our model but a check that the evaluation code
produces a calibrated null when there is nothing to find. It had only ever been run at 200 shuffles
for one score (`scripts/foundation_eval.py`). Now done properly:
`scripts/permutation_null.py --n-perm 2000 --workers 28`, all 31 assays, 62,000 shuffles,
`results/permutation_null.csv`.

| check | expected | observed |
|---|---|---|
| null mean of Spearman, per assay | 0 | max \|mean\| 0.0018 |
| null SD vs theory 1/sqrt(n−1) | ratio 1 | median **1.006**, range [0.977, 1.048] |
| macro under the null | 0 | mean +0.0001, SD 0.0094, 95% range [−0.018, +0.018] |
| observed out-of-fold macro 0.2444 | — | **0 of 2000 shuffles reach it**, p < 5×10⁻⁴ |

The agreement with 1/sqrt(n−1) across four orders of magnitude in n (162 to 149,710 variants) is
the real result: it says our Spearman, our variant-to-score row alignment and our tie handling are
right, which is what a wrong pipeline would most likely break silently. The null macro's SD of
0.0094 also sets the scale for reading the metric: differences of a few thousandths between
published leaderboard entries are inside the noise of the metric itself.

**A property of the benchmark found on the way.** Fitness values are heavily tied in several of the
largest assays: `Zhang_2020_cpeb3` has 111,417 variants taking only about 156 distinct values
(99.86% ties), and `Zhang_2024_line1_mini` (149,710), `Zhang_2024_line1_full`, `Zhang_2024_OR4K15`
and `Kobori_2016_osa` are all above 98%. Their null SDs still match theory, so the ranking
statistics are valid, but a Spearman on such an assay is determined by a coarse ordering, and the
apparent precision of a 100,000-variant assay overstates how much independent information it
carries. Worth one sentence in the paper's limitations.

## 19. Where the model fails, and what that says (2026-11-30, 22:35)

PROJECT.md: "Mutations our models cannot explain are reported as findings, not hidden." Of the 31
assays, the out-of-fold model is at or below zero on five. They are not a random five.

| assay | ours (out of fold) | bhatt alone | mean of 6 LMs | best LM | Rfam depth |
|---|---|---|---|---|---|
| Janzen_2022_fam31 | **−0.193** | −0.411 | −0.038 | +0.176 (NT) | 0 |
| Tome_2014_GFP_aptamer | **−0.137** | −0.057 | +0.031 | +0.219 (Evo 2) | 0 |
| Pitt_2010 | −0.034 | +0.069 | +0.019 | +0.190 (GenSLM) | 0 |
| Janzen_2022_fam1a1 | −0.026 | −0.097 | +0.201 | +0.318 (Evo 1.5) | 0 |
| Janzen_2022_fam1b1 | −0.012 | +0.085 | +0.129 | +0.281 (Evo 1.5) | 0 |

**All five have no Rfam family at all, and all five are RNAs that never existed in nature:**
in-vitro-selected aminoacylation ribozymes (Janzen 2022), an in-vitro-selected class II ligase
(Pitt 2010) and a protein-binding aptamer selected against GFP (Tome 2014). Three of the five have
`bhatt` negative — the folding ensemble is not merely uninformative there, it is anti-informative —
and the covariance model, which carries the largest weight in the fit, does not exist for any of
them. The global weighting then spends its weight on an expert that is pointing the wrong way.

This is the complement of the main result and it sharpens it rather than softening it. On natural
ribozymes, where a fold has been under selection, the folding ensemble beats every language model
by a factor of two. On molecules selected in a test tube for one function in one buffer, with no
evolutionary record, folding thermodynamics predicts their mutational landscapes *worse than
chance* while sequence models — which need no homologs — do better. The hypothesis in PROJECT.md is
that mutations act mainly by shifting the conformational ensemble; these five assays are where that
is false, and they have an obvious common cause rather than being scattered noise.

**What we cannot do about it, honestly.** The natural fix is to downweight the folding expert where
it is unreliable, but nothing label-free identifies that case: the unsupervised factor-analysis
weighting (which sees only the experts' mutual correlations, never fitness) does not catch it, and
conditioning on which experts are available was tested and rejected on development (Amendment 6
AD). Using these assays' own fitness values to decide would be exactly the test-set tuning the
pre-registration forbids. So the failure is reported, with its mechanism, and left in the headline
numbers — the 0.2444 macro and the 0.2452 ribozyme mean both include all five.

**One caveat on the table above.** "Best LM" is the maximum over six language models chosen per
assay after the fact, which is not a model anyone could have specified in advance; the honest
column is the mean of the six, and it still beats us on four of the five.

## 20. Few-shot adaptation: 10% of an assay's labels is worth +0.14 Spearman (2026-12-02, Amendment 7)

Submitted as job 9042717 on 2026-11-30 at 21:58 and read for the first time on 2026-12-02. The
protocol (PREREG Amendment 7 AG–AJ) was fixed before any number existed: a pre-declared random 10%
of each assay is the adaptation set, everything is scored on the other 90%, each assay gets a
Gaussian posterior over its expert weights whose prior mean is the Amendment 6 AA out-of-fold global
weight vector, and the prior width ν is chosen out of fold over family groups — never per assay.

`python scripts/fewshot.py --split dev` then `--split all`.

| model (all scored on the same 90% evaluation sets) | Ribozyme | tRNA | Aptamer | macro | count-controlled |
|---|---|---|---|---|---|
| **few-shot (10%), ν out of fold** | **0.3896** | 0.5312 | 0.2343 | **0.3850** | **0.2579** |
| zero-shot (the Amendment 6 AA model) | 0.2463 | 0.4746 | 0.0063 | 0.2424 | 0.1559 |
| `cm` alone | 0.2928 | 0.3776 | — | 0.3352 | 0.1171 |
| `bhatt` alone | 0.1724 | 0.2831 | 0.1039 | 0.1865 | 0.1178 |
| `lm_evo2` alone | 0.0675 | 0.3898 | 0.1134 | 0.1902 | 0.0862 |

**Primary test (AI.1), both splits, stated as registered — the paired difference with a cluster
bootstrap over family groups:**

| | difference | 95% CI | wins | Wilcoxon p |
|---|---|---|---|---|
| development, 21 assays | +0.1383 | [+0.0851, +0.1911] | 21/21 | <1e-4 |
| all 31 assays | **+0.1404** | **[+0.0923, +0.2294]** | **31/31** | <1e-4 |
| ribozymes only (26) | +0.1433 | [+0.0888, +0.2137] | 26/26 | <1e-4 |

The interval excludes zero on every cut and the sign is unanimous across all 31 assays, which is the
strongest result in the project. Three things make it believable rather than circular:

1. **The evaluation variants are never seen.** The split is by variant, disjoint, seeded per assay,
   and declared before the run; the adaptation Gram matrices are built from the 10% only.
2. **A fitted readout cannot be the cause.** Spearman is invariant to any monotone transformation,
   so re-scaling or re-centring an assay's predictions changes nothing. The entire gain has to come
   from re-weighting the experts, which is what the test was built to isolate.
3. **The zero-shot row reproduces the headline.** Scored on these 90% subsets it gives macro 0.2424
   against 0.2444 on full data (§17) — the subsetting itself costs 0.002.

**Where the gain comes from.** §19's five failures mostly reverse once the assay can speak for
itself:

| assay | zero-shot | few-shot | adapted w_bhatt |
|---|---|---|---|
| Janzen_2022_fam31 | −0.188 | **+0.390** | −0.068 |
| Janzen_2022_fam1b1 | −0.002 | **+0.324** | +0.097 |
| Janzen_2022_fam1a1 | −0.022 | **+0.302** | −0.001 |
| Tome_2014_GFP_aptamer | −0.153 | **+0.150** | +0.013 |
| Pitt_2010 | −0.054 | −0.034 | +0.257 |

This is exactly the diagnosis §19 reached. On the in-vitro-selected RNAs the global weighting was
spending weight on a folding expert that points the wrong way; given 10% of the labels the posterior
simply takes that weight away (`w_bhatt` goes to zero or negative on three of the four it rescues),
and the assay becomes predictable. `Pitt_2010` is the one that does not recover, and it is the one
where the posterior does the *opposite* — it raises `w_bhatt` to +0.257 and still fails, so there
the problem is not the weighting.

**A correctness check that fell out of the run.** On assays with no covariance model, `w_cm` comes
back at 0.223 — the prior mean, to three decimals. With the expert column identically zero that
direction is unidentified by the likelihood, so the posterior must return the prior there, and it
does. That is the Bayesian machinery visibly doing the right thing rather than a coincidence.

**Two honest limits.**

- **ν hit the edge of its grid in all 15 folds** (ν=1.0, grid `[0.003 … 1.0]`). The out-of-fold
  selection is therefore degenerate: every fold wanted the weakest prior offered. The gain is a
  **lower bound** on what this model class can do. Widening the grid is a design change, and the
  31-assay numbers are already computed, so re-running it against them would be selection informed
  by the very set it is scored on. Not done. If it is ever widened, that must happen on development
  only and be logged as a new amendment.
- **This number is not comparable to the published leaderboard.** PROJECT.md working rule 2: the two
  evaluation settings are never mixed. Evo 2's 0.2120 is zero-shot. 0.3850 may be compared only to
  the 0.2424 on the same 90% subsets, which is what the primary test does. The paper must not place
  0.3850 next to a published zero-shot column.

## 21. The out-of-scope control: it fails as registered, and the reason is mutation count (2026-12-02, Amendment 8)

Job 9042754. 17 of the 39 out-of-scope assays have a construct ≤425 nt (the eligibility rule fixed
in Amendment 8 AK): 15 mRNA-coding — the actual control — and 2 mRNA-splicing, reclassified in
advance as a possible third domain rather than a control.

**The registered prediction (AL) was "bhatt near zero" on the coding assays. As written, it fails.**

| | mean | median | \|ρ\|>0.1 | Wilcoxon p |
|---|---|---|---|---|
| `bhatt`, exactly as registered | **+0.0882** | +0.0841 | 6/15 | 0.0006 |
| `bhatt` given mutation count (post-hoc) | +0.0185 | +0.0186 | 2/15 | 0.25 |
| in scope, for reference | 0.1865 | — | — | — |
| in scope given mutation count | 0.1178 | — | — | — |

Amendment 8 says what to do about that: "if |rho| is comparable to the in-scope ribozyme mean of
0.172, the ensemble interpretation of our main result is undermined and the paper must say so." At
+0.088 it is about half the in-scope figure and clearly not zero, so the control is reported as
failed in its registered form.

**The confound, and why it is not an excuse.** `bhatt` is the Bhattacharyya coefficient between a
variant's pairing-state marginals and the wild type's — an *ensemble distance from wild type*. It
necessarily grows with the number of substitutions. In Tsuboyama 2023 the median variant carries
8–18 mutations, and the dominant determinant of measured protein stability is also the number of
substitutions. Any score that counts mutations therefore correlates with fitness there. This is the
reason the project has carried a count-controlled partial Spearman as a co-primary metric since
Amendment 1, and it is the same correction applied to every in-scope number.

Controlling for it, coding `bhatt` is +0.0185 with p 0.25 and only 2 of 15 assays above 0.1 — near
zero, as predicted. Meanwhile the in-scope value survives the same correction at 0.1178, a factor of
six larger. Two further details support reading the raw +0.088 as counting rather than folding:

- The largest raw value, `F7YBW8_MESOW_Ding_2023` at **+0.235**, becomes **−0.119** once mutation
  count is removed. It was the confound almost exactly.
- In the 5 coding assays with ≥10 single mutants, where the confound cannot act at all, raw `bhatt`
  on single mutants alone is −0.050, +0.091, −0.267, −0.110, +0.120: **mean −0.043**, no signal.

**How the paper must state this.** Not as "the control passed". The registered test failed; a
pre-existing co-primary metric, applied post-hoc here, shows the failure is attributable to a
specific confound, and two independent checks agree. The claim that survives is the narrower one:
*after controlling for mutation count, the folding score carries six times more signal on structured
ncRNAs than on protein-coding mRNAs, where it is statistically indistinguishable from zero.*

**The splicing assays (post-hoc interpretation, as flagged in AL).** `Julien_2016_mRNA` is the clean
case: every one of its 189 variants is a single mutant, so raw and count-controlled are the same
number, **+0.163**. `Ke_2017_mRNA` gives +0.165 raw and +0.173 count-controlled, but its 142 single
mutants alone give **−0.304**, which contradicts both. So one splicing assay supports extending the
hypothesis to splice-site accessibility and the other is internally inconsistent; the paper should
cite `Julien_2016` and report `Ke_2017`'s disagreement rather than averaging them into one claim.

## 22. Approach 3's independent probing check: better physics, by one chemical probe only (2026-12-02, Amendment 9)

Job 9042767, the full 3,000-sequence version of the 80-sequence pilot disclosed in Amendment 9 AN.
RNAGym's `secondary_structure_prediction` split (RMDB/Ribonanza): 792,526 measurements, 249,259
after SNR ≥ 2, length ≤ 200 and restriction to DMS/2A3, then 3,000 sampled at seed 562. Per sequence
the comparison is Spearman between measured reactivity and P(nucleotide unpaired) — a posterior
marginal of the Boltzmann ensemble — under the learned θ versus under Turner 2004 (θ=0), paired,
since the two models see identical data. This shares no sequence and no measurement type with the
fitness assays.

| | n | learned | Turner | difference | wins | Wilcoxon p |
|---|---|---|---|---|---|---|
| **pooled (primary)** | 3000 | 0.5268 | 0.5140 | **+0.0128 [+0.0094, +0.0160]** | 57.4% | 1e-23 |
| 2A3 | 1432 | 0.4719 | 0.4337 | **+0.0382** | 69.6% | 2e-75 |
| DMS | 1568 | 0.5769 | 0.5873 | **−0.0104** | 46.3% | 0.00025 |

**The primary passes: the learned corrections agree better with independent probing data**, interval
clear of zero. But the effect is entirely 2A3, and on DMS the learned θ is *significantly worse*.
The 80-sequence pilot had reported +0.0262 with DMS at +0.0006; at 3,000 sequences the pooled effect
is less than half that and DMS has turned negative. The pilot overstated it, and that is why it was
registered as a pilot.

**What the split can and cannot be attributed to.** The identifiable corrections are per-pair:
AU +0.70, CG −0.76, GU +0.50 kcal/mol (§11). All three pair types move, and the largest single
correction involves C and G, so it is *not* true that θ acts only where DMS cannot see — an earlier
reading of the pilot that claimed this was wrong. What is true is narrower: DMS reports reactivity
only at **A and C**, 2A3 at all four bases, so DMS scores each sequence on a subset of positions and
sees only part of the change in pairing state that θ produces. Two further facts belong next to the
split before anyone interprets it:

- Turner's baseline is already much higher on DMS (0.5873) than on 2A3 (0.4337), so there is less
  headroom on DMS to begin with.
- The DMS loss (−0.0104) is a quarter the size of the 2A3 gain (+0.0382), though with n≈1500 each
  both are far from the noise.

So the defensible statement is that the corrections help on the probe that sees all four bases and
very slightly hurt on the probe restricted to A/C, with no single number summarising both. Whether
that is the base-restriction, the ceiling, or a genuine mis-specification at A/C positions is not
resolved by this experiment, and the paper should say so rather than pick one.

**What this does to Approach 3.** APPROACHES.md set the support condition as learned θ improving
held-out-family prediction **and** probing agreement. The first half failed decisively (§15.4:
−0.0464 [−0.0545, −0.0199], winning 1 of 9 held-out assays). The second half now passes, on one
probe of two. So **Approach 3 is not supported as specified** — the conjunction is not met — and the
project reports it that way.

What the two halves together do establish is *which* explanation of the §15.4 failure is right. The
learned energetics are not fitting mutational-scan idiosyncrasies: an orthogonal experiment, with a
different measurement type on different molecules, prefers them. They are modestly better structural
physics that nonetheless ranks fitness worse. That localises the limiting factor in the
ensemble → function readout rather than in the energy model, which is the same conclusion §15.4
reached from the fitness side alone and is the more useful negative result for the paper.

## 23. Under RNAGym v0.2 we rank 2nd of 30, and 1st among models that score every variant (2026-12-02, Amendment 10)

`python scripts/aggregate_v02.py`. Amendment 10 was committed **before** this script produced any
number, and it registered all three outputs below in advance so there is nothing to select between.
No model was refitted and no variant rescored: the out-of-fold procedure of Amendment 6 AA was re-run
only to recover per-**variant** predictions (`hier_oof_all.csv` saved per-assay Spearman only), and
the script asserts it reproduces the published per-assay values to 1e-9 before aggregating. It does
(max |Δρ| and |Δρ_partial| both < 1e-9; v0.1.1 macro reproduced at 0.2444).

### 23.1 Both aggregations

| | macro | 95% CI | Ribozyme | tRNA | Aptamer |
|---|---|---|---|---|---|
| v0.1.1, 31 assays (as pre-registered, §17) | 0.2444 | [0.1734, 0.3107] | 0.2452 | 0.4725 | 0.0155 |
| v0.1.1, count-controlled | 0.1573 | [0.1275, 0.1824] | 0.1643 | 0.1921 | 0.1157 |
| **v0.2, 29 assays, 27 molecules** | **0.2331** | **[0.1657, 0.2979]** | 0.2386 | 0.4453 | 0.0155 |
| v0.2, count-controlled | 0.1493 | [0.1252, 0.1721] | 0.1539 | 0.1783 | 0.1157 |

The 0.2444 → 0.2331 drop is entirely protocol: dropping `Beck_2022_ribozyme` (which we scored
+0.348) and `Kobori_2016_osa_ribozyme`, and collapsing two molecule pairs
(`Domingo_2018`+`Li_2016` tRNA, 0.5017/0.5525 → 0.5271; the two Zhang line1 assays, 0.2613/0.1718 →
0.2165). Averaging the tRNA pair is what costs the most, because tRNA carries a third of the macro.

### 23.2 Against the published v0.2 table

| rank | model | macro |
|---|---|---|
| 1 | EVmutation\* | 0.3034 |
| **2** | **FOLD-FIT (ours)** | **0.2331** |
| 3 | RNA-2Di | 0.2165 |
| 4 | AIDO.RNA (650M) | 0.2109 |
| 5 | Evo 2 (40B) | 0.2053 |
| 6 | Evo 2 (20B) | 0.2052 |

**Second of thirty entries, and first among every model that scores all 29 assays.** The one model
above us, EVmutation, is scored on the 59.5% of variants its Riboseek alignments cover (22 of 29
assays). Amendment 10 AQ fixed in advance what we do about that: we do **not** compute our own score
on EVmutation's covered subset, because that subset is defined by another model's alignment coverage
and scoring it would reward exactly the coverage bias `scripts/leaderboard.py` filters out of our own
selection (§16, where `cm` alone reached 0.332 on the 18 of 31 assays it could score).

**The honest limit is the same one as in §17.** Our CI [0.1657, 0.2979] still contains RNA-2Di's
0.2165, AIDO.RNA-650M's 0.2109 and Evo 2 40B's 0.2053. Ranking second is a point-estimate statement;
at 95% the macro does not separate us from the models just below. The macro is a mean of three
category means over 23 + 2 + 2 molecules, and v0.2's own README says the same thing in its own words:
"Ranks that differ by less than about 0.01 should not be read as meaningful separations" and the two
small categories "carry outsized, higher-variance weight".

### 23.3 Within mutation count: ribozymes, where the claim is strongest

v0.2 added per-mutation-count tables so that "the number of mutations alone ranks nothing" — the
count-controlled co-primary this project has carried since Amendment 1 F, arrived at independently.
Our values in their exact form (counts never averaged; molecules averaged first):

| mutations | **ours** | EVmutation | RNA-2Di | Evo 2 40B | AIDO 650M | RNA-ERNIE | molecules |
|---|---|---|---|---|---|---|---|
| 1 | **0.269** | 0.233 | 0.178 | 0.080 | 0.042 | 0.021 | 17 |
| 2 | 0.184 | 0.170 | **0.209** | 0.067 | 0.036 | 0.025 | 22 |
| 3 | 0.152 | 0.132 | **0.197** | 0.077 | 0.047 | −0.024 | 12 |
| 4 | 0.139 | 0.127 | **0.151** | 0.090 | 0.045 | 0.013 | 12 |
| 5 | 0.090 | −0.012 | **0.112** | 0.042 | −0.000 | 0.048 | 10 |
| 6 | **0.111** | −0.013 | 0.111 | 0.060 | 0.026 | 0.057 | 8 |
| 7 | 0.082 | −0.033 | **0.106** | 0.046 | 0.049 | 0.097 | 8 |
| 8 | 0.065 | 0.034 | **0.091** | 0.026 | 0.016 | 0.015 | 5 |
| 9 | 0.010 | −0.065 | **0.060** | 0.050 | 0.030 | 0.021 | 4 |

Three readings, in order of how well they hold up:

1. **We beat every pretrained language model at every ribozyme mutation count.** Evo 2 40B never
   exceeds 0.090 and sits near 0.05 from 5 mutations on; we are above it at all nine counts. This is
   the §17 finding — folding physics beats sequence models on ribozymes — surviving the one control
   that removes the mutation-count prior entirely. It is the most robust claim in the project,
   because it holds at nine independent counts rather than resting on one aggregate.
2. **EVmutation collapses on multi-mutants and we do not.** It is closest to us at 1 mutation
   (0.233 against our 0.269) and then goes *negative* at 5, 6, 7 and 9. An alignment-based
   pairwise model extrapolates badly away from the observed sequence neighbourhood, which is the
   §11 finding in a different form. Since 99.4% of ncRNA variants are multi-mutants, its
   macro-leading 0.3034 rests mostly on where it is weakest, on the subset it covers.
3. **RNA-2Di beats us at most mid-range counts, and that must be said plainly.** It is ahead at
   2, 3, 4, 5, 7, 8 and 9 mutations, we are ahead at 1 and tied at 6. It is a dinucleotide
   substitution log-odds score with no pretraining and no folding — a very cheap model — and on
   ribozyme multi-mutants it is the one to beat, not Evo 2. Our advantage over it is at single
   mutants (0.269 vs 0.178) and in the macro (0.2331 vs 0.2165); it is not a uniform win.

**Where we are weak.** On tRNA we lose to the language models at low counts (1 mutation: ours 0.295
vs AIDO 650M 0.539, Evo 2 40B 0.392, EVmutation 0.439) — consistent with tRNA being the one category
with deep alignments and strong evolutionary signal, where §17 already showed the covariance model
carrying the weight. On aptamers (2 molecules) nobody separates. No CI is attached to any of these
margins: the published tables give category × count aggregates only, never per assay, so a paired
test remains impossible for the same reason as in §17.2.

### 23.4 What this changes in the write-up

- PROJECT.md's premise that the benchmark contains **no alignment-based fitness model is now false** —
  EVmutation leads it. The premise that it contains no thermodynamic-ensemble model still holds, and
  that is the gap we occupy. The Significance section has to be rewritten accordingly.
- The headline comparison should be the v0.2 one, with the v0.1.1 number kept as the
  pre-registered original, exactly as Amendment 10 AP requires. Both go in the paper.
- The strongest sentence we can write is **not** about the macro. It is: *on ribozymes, at every
  mutation count from 1 to 9, an ensemble-based probabilistic model ranks mutations better than
  every pretrained RNA language model on the benchmark, including Evo 2 40B.*

## 24. Amendment 11, refinement 1 of 2: the amortized covariate gate is declined (2026-12-03)

`python scripts/refinements.py --option gate`. Registered in Amendment 11 AR before implementation;
the decision rule in AT is the Amendment 6 AA development macro of **0.2853**, with no tolerance.

**Result: development macro 0.2836, a difference of −0.0017. Declined.** Per AT it is not run
against the benchmark set, and the simpler model stands.

The idea was the parsimonious form of Amendment 6 AD. AD split all eight expert weights into two
free blocks by whether a covariance model exists and lost on development (0.2820); the diagnosis was
variance, so this version spends exactly **one** shared scalar instead:
`w_{a,bhatt} = μ_bhatt + β·z_a`, with `z_a` a standardized label-free covariate and `β ~ N(0,1)`.
The out-of-fold selection chose `has_rfam` in 4 of 10 folds and `log(1+alignment_depth)` in 6.

**Why it failed is more interesting than that it failed.** The fitted β is negative in 9 of 10
folds (−0.004 to −0.039). The registered motivation expected the opposite sign: assays with no
alignment are the ones where folding is anti-informative, so the gate was supposed to *raise* the
folding weight where evidence of a fold exists and lower it where none does. Instead the model
learned **substitution between experts, not reliability**: where an Rfam covariance model exists it
carries the signal, so the folding expert is needed less. That is a real effect, but it is not the
effect the failure analysis of §19 called for.

The per-assay consequence is the clearest part:

| assay | baseline | with gate | Δ |
|---|---|---|---|
| Janzen fam31 | −0.1784 | **−0.2250** | **−0.0466** |
| Soo 2021 | 0.0812 | 0.0579 | −0.0233 |
| Domingo 2018 tRNA | 0.4938 | 0.4739 | −0.0199 |
| Janzen fam1a1 | 0.0344 | 0.0190 | −0.0154 |
| … 15 assays improve … | | | ≤ +0.0094 each |
| Li 2016 tRNA | 0.5511 | 0.5605 | +0.0094 |

Fifteen of 21 assays improve, but every improvement is in the third decimal, while the four losses
are an order of magnitude larger. **The gate loses most on `Janzen_2022_fam31`, the single assay it
was designed to rescue.** A one-parameter gate fitted across all assays estimates the average
relationship between the covariate and the folding weight, and that average is dominated by the
expert-substitution effect; fam31 is not an average assay, it is the extreme case where `bhatt` is
strongly anti-correlated with fitness (−0.411), and the shared scalar pushes it the wrong way.

**What this closes.** Two different parameterisations of "condition the weights on which evidence
an assay has" — a free block per pattern (AD) and a single shared scalar (AR) — have now both been
tested on development and both lost. The conclusion of §19 stands and is strengthened: *nothing
label-free that we have tried identifies the assays where folding thermodynamics is anti-informative*.
The failure is not a missing covariate in our model; it is that the covariate which predicts failure
(no Rfam, zero alignment depth) also predicts the absence of the expert that would compensate.

## 25. Amendment 11, refinement 2 of 2: the Student-t measurement model is declined (2026-12-03)

`python scripts/refinements.py --option tdist`. Registered in Amendment 11 AS before implementation.

**Result: development macro 0.2751 against the 0.2853 baseline, −0.0102. Declined.** Per AT it is
not run against the benchmark set.

The motivation was real and is worth keeping in the paper even though the model failed. The readouts
are severely quantized — `Zhang_2020_cpeb3` reports 111,417 variants on 156 distinct values,
`Zhang_2024_line1_mini` 149,710 on 474, and 8 of the 31 assays are over 50% tied, holding 62% of all
variants. A score built from small integer read counts has per-variant precision varying by orders
of magnitude, and the Gaussian likelihood treats every variant as equally informative. Since RNAGym
publishes `dms_score` only and never the counts, the faithful negative-binomial model is not
identifiable, so this tested the identifiable surrogate: a Gaussian scale mixture,
`y | u ~ N(x'w, σ²/u)` with `u ~ Gamma(ν/2, ν/2)`, marginalizing to a Student-t and fitted by EM.

**The data chose the Gaussian.** Selected out of fold, **ν = ∞ won in 9 of the 10 folds.** In those
folds the model *is* the Gaussian, so its predictions are bit-identical to Amendment 6 AA: 20 of the
21 assays reproduce the baseline to 1e-9. The entire difference comes from one assay:

| assay | baseline | Student-t | Δ |
|---|---|---|---|
| Tome_2014_NELFE_aptamer | 0.1874 | 0.1567 | **−0.0307** |
| the other 20 assays | — | identical | 0.0000 |

and −0.0307 / 3 = −0.0102, the macro difference exactly. The one fold that selected a finite ν
(ν = 2, the heaviest tail offered) was the NELF-E aptamer fold, and that choice made its own
out-of-fold assay worse. So the refinement did not fail because down-weighting imprecise variants is
wrong in principle; it failed because the out-of-fold selector almost always declined to use it, and
the single time it did, it was a selection error.

**Two things worth carrying into the write-up.**

1. **Robustness is not the missing ingredient.** Heavy quantization does not by itself mean the
   Gaussian likelihood is costing us ranking accuracy. With ν selected honestly out of fold, the
   evidence prefers equal weighting of variants within an assay. That is a cleaner statement than
   "we did not try", and it is backed by a nested switch-off that the selection itself exercised.
2. **The macro's fragility is now quantified from the inside.** A single assay moving by 0.031
   moved the headline statistic by 0.010, because development has exactly one aptamer and the macro
   weights the three categories equally. This is the same structural weakness §17.2 and §23.2
   describe from the bootstrap side, observed here as a direct lever. It is an argument for quoting
   the ribozyme figure, which rests on 12 family groups, as the resolved claim.

### Both refinements declined: what Amendment 11 settles

Six refinements have now been tested on development and declined: pattern-conditional weight blocks
(AD), τ tuning (AE), a Potts expert, full-pool unsupervised factor analysis, the amortized covariate
gate (§24) and the Student-t measurement model (§25). Two of the six — AD and the gate — attacked
the §19 failure mode from different parameterisations and both lost; one attacked the measurement
process and the selector declined to use it.

The model in §17/§23 stands unchanged, and it stands having survived six documented attempts to
improve it, each pre-registered, each evaluated out of fold on development only, none of them run
against the benchmark set. That record is a stronger claim about the model than another 0.01 of
macro would have been.

## 26. MechMix-ZS is ACCEPTED on development: the first refinement that clears its bar (2026-12-03, Amendment 12)

`python scripts/mechmix_zs.py --split dev` then `python scripts/mechmix_expert.py`. Registered in
Amendment 12 before implementation, including both switch-offs and the accept threshold.

Approach 4 was a latent-mechanism model that could only score its own assay and only variants with
at most two substitutions. Amendment 12 AU removed both limits: the indicator is amortized onto
label-free position covariates (`logit q_p = w'f_p`), and the monotone readout `h` is dropped
because Spearman cannot see it, which makes the mean-field expectation exact at any mutation count.
The ranking score is `b1·S_ai + b2·Σ_{p∈M_ai} q_p` — the ensemble score, adjusted by how much of the
variant's mutational load lands on positions the model expects to matter beyond the fold.

### 26.1 Standalone, against the two registered switch-offs

| model | macro | Ribozyme | tRNA | Aptamer |
|---|---|---|---|---|
| **MechMix-ZS (full)** | **0.2959** | 0.1791 | 0.4273 | 0.2814 |
| `w = 0`: ensemble + mutation count | 0.2795 | 0.1719 | 0.3894 | 0.2774 |
| `b2 = 0`: ensemble alone (`bhatt`) | 0.2342 | 0.1468 | 0.2815 | 0.2745 |

- against the **mutation-count** switch-off: +0.0114 per assay, **18 of 21 assays**;
- against **ensemble alone**: +0.0473 per assay, 17 of 21.

The first row is the one Amendment 12 AV called decisive. Mutation count alone scores 0.18 on the
published leaderboard, so a mechanism term that merely counted substitutions would be worthless;
the position features clear that bar on 18 of 21 assays. The fit is also stable: every one of the
10 folds selected the same `λ_w = 0.03`, with `b1` in [+0.68, +1.06] and `b2` in [−0.085, −0.062].
Signs are as the hypothesis requires — the ensemble helps, and mutations at high-`q` positions hurt.

A standalone macro of 0.2959 from `bhatt` plus seven label-free position features is already above
the **eight-expert** combined model's 0.2853 on the same assays.

### 26.2 The accept test: as a ninth expert

Amendment 12 AW does not accept a standalone number. The expert column is built
leave-one-family-group-out, so no variant's mechanism score comes from a model that saw its own
family's labels, and only then enters the usual nested fit.

| | macro | count-controlled |
|---|---|---|
| 8 experts (Amendment 6 AA) | 0.2853 | 0.1542 |
| **9 experts (+ MechMix-ZS)** | **0.2991** | **0.1586** |
| difference | **+0.0137** | +0.0044 |

16 of 21 assays improve. The 8-expert row reproduces §17's development figure exactly, which is the
check that the comparison is like-for-like. **Accepted** under AW: the gain clears the 0.01 the
amendment set as the resolution floor.

### 26.3 What the fitted weights say

| expert | 8-expert | 9-expert |
|---|---|---|
| `bhatt` | +0.116 | **−0.011** |
| `cm` | +0.201 | +0.200 |
| `lm_NT` | +0.107 | +0.089 |
| `lm_RNAErnie` | +0.080 | +0.056 |
| `mechmix_zs` | — | **+0.160** |

**MechMix-ZS absorbs the folding expert entirely.** `bhatt` falls from +0.116 to −0.011, which is
what should happen: MechMix-ZS *contains* `bhatt` as its `b1·S` term, so once it enters, the raw
ensemble score is redundant. Meanwhile the covariance model is untouched at +0.200, so the mechanism
term is complementary to evolutionary constraint rather than a substitute for it. That is the
cleanest statement of the project's hypothesis the numbers have produced: the folding ensemble
matters *through* where the mutations land, not as a bulk score.

### 26.4 One deviation from the registered specification, and why

Amendment 12 AU lists `pi` as a free parameter of the variational bound. At its optimum
`pi = mean(q)` the KL term is **minimized by a constant `q`**, so as written it pushes toward
saturation rather than away from it — and once `q` saturates the sigmoid gradient vanishes and the
position weights can never leave zero. The first fit did exactly that: `q = 1.000` at every
position, all feature weights identically zero, the model silently collapsed into its own `w = 0`
switch-off while still reporting a plausible macro.

The fix is to include the intercept in the ridge penalty, which keeps `q` in the responsive range.
Logged here because the amendment did not specify it and the choice is load-bearing: without it the
reported number would have been a mutation-count baseline wearing the model's name. This is also
the reason AV pre-registered that switch-off — it is what made the collapse detectable.

### 26.5 Status

This is the **first of seven** pre-registered refinements to be accepted on development. Per
Amendment 12 AW, acceptance permits one run against the 31-assay and 29-assay aggregations with
cluster intervals. **That run has not been made** and requires Ege's explicit per-run approval, as
every benchmark-set run in this project has. Nothing here touches the held-out assays, which were
spent under Amendments 3–5.

## 27. The aptamer category, and the conservation feature (2026-12-03)

Two follow-ups requested after §26, both on development or on label-free metadata.

### 27.1 Why the aptamer category scores 0.0155, and why nothing should be done about it

The aptamer cell carries a third of the macro and sits at 0.0155, so it is the largest single lever
on the headline number. It is also the one that must not be pulled: with two assays in the category,
any aptamer-targeted change is fitted to two data points and scored on a metric those two points
dominate. The diagnosis below is reported as analysis; no model change follows from it.

| | `Tome_2014_GFP` | `Tome_2014_NELFE` |
|---|---|---|
| split | held-out | development |
| variants | **417** | 2,652 |
| Rfam family / alignment depth | none / 0 | none / 0 |
| reference structure | WT MFE fallback | WT MFE fallback |
| `bhatt` | below ±0.09 | **+0.274** |
| strongest signals | `lm_NT` **−0.235**, `lm_evo2` **+0.219** | `bhatt` +0.274, `S3` +0.199 |

**The category mean averages two unlike things.** NELF-E is not a failure at all: the folding
ensemble predicts it better than its own category average, and the combined model scores it +0.168
to +0.28. GFP is unpredictable by anything in the pool — 417 variants, no homologs, a reference fold
that is only the wild type's MFE structure, every structural score at or below zero, and the two
strongest language models **disagreeing in sign**. Opposite-signed strong predictors is what noise
looks like when it has structure. There is no reweighting that fixes it, and with one aptamer in
development there is no out-of-fold way to validate a fix even if one were proposed.

**A hypothesis that died, usefully.** 40.5% of GFP variants and 55.5% of NELF-E variants are
*structurally incompatible* — a mutation makes a reference pair impossible, so S2 is −∞ and they are
ranked last and tied. That looked like a marker of a poor MFE-fallback reference. It is not:
incompatibility averages **68.1% on the 18 assays with a real Rfam reference and 70.6% on the 13
using the MFE fallback**, and the worst case in the whole benchmark is `Kobori_2018_ribozyme` at
99.8%, which has a genuine Rfam structure. So the incompatibility rate says nothing about reference
quality. What it does say is that **S2 is close to useless as a ranking score benchmark-wide**,
because most variants are tied at −∞ — which is a retrospective argument for the Amendment 1 F
decision to make the reference-free `bhatt` the primary zero-shot score.

### 27.2 Conservation as a position feature: helps alone, redundant in the pool

Amendment 12 AU declared conservation among the position covariates, and §26.4 recorded that it was
dropped at implementation because per-assay alignments are not stored. It is now included in the
available form: for each position, how much the covariance model penalizes mutating it, averaged
over the variants that touch it and standardized within the assay, with zero and a flag for the 12
of 21 development assays that have no covariance model. It is derived from the CM, never from
fitness, so it is label-free.

It takes weight **+0.138**, third largest of the nine features, with the sign the hypothesis
requires: more conserved positions are more likely to matter beyond the ensemble.

| | standalone macro | as a ninth expert |
|---|---|---|
| MechMix-ZS, 7 structural features | 0.2959 | 0.2991 |
| **MechMix-ZS, + conservation (9 features)** | **0.3004** | **0.2991** |

- Standalone it is a real gain: 0.2959 → 0.3004, and the margin over the mutation-count switch-off
  widens from +0.0114 to **+0.0169**, now winning 19 of 21 against ensemble-alone rather than 17.
- **As a ninth expert it changes nothing: 0.2991 either way.** The covariance model is already in
  the pool at weight +0.190, so the evolutionary signal conservation carries is signal the combined
  model already had. Count-controlled improves only from 0.1586 to 0.1593.

So the conclusion is split and should be reported that way: conservation genuinely improves the
*mechanism model*, and is redundant with the *covariance expert* once the models are combined. The
accepted configuration and its +0.0137 over the eight-expert baseline are unchanged, so §26's
accept decision stands on its own without this feature.

## 28. THE SINGLE PERMITTED BENCHMARK RUN: the development gain does not transfer (2026-12-04)

`python scripts/mechmix_zs.py --split all && python scripts/mechmix_expert.py --split all`.
Authorized by Ege on 2026-12-03; this is the one run Amendment 12 AW permits, and it is reported
exactly as it came out.

### 28.1 The result

| | v0.1.1 (31 assays) | v0.2 (29 assays) |
|---|---|---|
| 8 experts (Amendment 6 AA) | **0.2444** [0.1734, 0.3107] | **0.2331** [0.1657, 0.2979] |
| 9 experts (+ MechMix-ZS) | 0.2414 [0.1561, 0.3207] | 0.2296 [0.1486, 0.3076] |
| difference | **−0.0030** | **−0.0035** |

Count-controlled: 0.1573 → 0.1562 (31 assays), 0.1493 → 0.1474 (v0.2). **The +0.0137 measured on
development does not transfer; on the benchmark the refinement is very slightly negative.** Rank is
unchanged at 2 of 30 either way, with EVmutation the only entry above.

(The script prints "DECLINED" here because it reuses the development threshold of 0.2853, which is
meaningless against the 31-assay set. That string is an artifact, not a decision: Amendment 12 AW
made acceptance a development question and this run a report, not a second gate.)

### 28.2 Why it reverses, and it is not noise

Per assay the refinement is **positive**: mean +0.0095, improving **22 of 31 assays**. Both
well-populated categories improve:

| category | molecules | 8 experts | 9 experts | Δ |
|---|---|---|---|---|
| Ribozyme | 23 | 0.2386 | **0.2511** | **+0.0125** |
| tRNA | 2 | 0.4453 | **0.4618** | **+0.0165** |
| Aptamer | 2 | 0.0155 | **−0.0240** | **−0.0395** |

and (0.0125 + 0.0165 − 0.0395)/3 = −0.0035, the macro difference exactly.

**A model that improves 22 of 31 assays and both large categories is scored worse because of two
assays.** The aptamer category holds two molecules and one third of the metric, so a 0.04 move
there outweighs gains across 23 ribozymes. This is the same structural fragility §17.2, §23.2 and
§25 describe, and it is the most direct demonstration of it in the project: here the metric and the
per-assay evidence point in opposite directions, and the metric wins by construction.

§27.1 predicted this exposure before the run, for the right reason — one of the two aptamers
(`Tome_2014_GFP`) is unpredictable by anything in the pool, so any change to the pool moves that
cell essentially at random, and the macro amplifies it threefold.

### 28.3 What is reported as the headline, and why

**The pre-registered eight-expert model of §17/§23 remains the primary result**: v0.2 macro 0.2331,
second of thirty, first among models that score every variant. MechMix-ZS is reported as a
refinement that was accepted on development and **did not transfer to the benchmark**.

Adopting the nine-expert model because it improves ribozymes, after seeing that it loses the macro,
would be selection on the benchmark set — the precise failure the pre-registration exists to
prevent. The per-category table above is reported in full so a reader can see the trade; the
headline follows the rule that was fixed in advance, not the number that flatters us.

Two things the refinement does establish, and they survive the macro result:

1. **The mechanism model absorbs the folding expert at benchmark scale too.** `bhatt` falls from
   +0.120 to −0.016 while MechMix-ZS takes +0.180 — a larger weight than it had on development —
   and the covariance model stays at +0.191. The hypothesis-level claim of §26.3 replicates on all
   31 assays: the folding ensemble matters through *where* the mutations land.
2. **Ribozymes improve by +0.0125 at benchmark scale**, consistent with the development result and
   with the direction of every switch-off comparison in §26.

### 28.4 Modelling is closed

This was the last permitted run under the last modelling amendment. Seven refinements were
pre-registered and tested: six declined on development, one accepted on development and then shown
not to transfer. No further model variants will be proposed against this benchmark. The remaining
work is the write-up.

## 29. The failures are not missing signal, they are INVERTED signal (2026-12-04)

Asked whether coevolutionary signal could be imported from another dataset, in the way AlphaFold's
accuracy rests on alignment depth. The investigation answered a different and better question. This
section is analysis of existing scores; no model was fitted and nothing here touches the benchmark.

### 29.1 "No alignment" does not explain the failures

| | assays | our out-of-fold rho |
|---|---|---|
| Rfam family present | 18 | — |
| covariance-model file present | 18 | — |
| alignment depth > 0 | 12 | — |
| **Rfam present but depth 0** | 6 | 0.10 to **0.53**, mean ≈ 0.37 |
| **no Rfam at all** | 13 | **−0.19 to +0.47** |

The six assays with an Rfam family but zero effective depth score *well*. And the thirteen with no
Rfam at all contain both our worst assays and three of our best — `McRae_2024_5tu` (+0.465),
`McRae_2024_t1` (+0.414), `Zhang_2024_OR4K15` (+0.285) are all in-vitro RNAs with no Rfam family,
and the folding ensemble predicts them very well (`bhatt` +0.360, +0.382, +0.254). **Alignment
availability does not separate success from failure**, which retires the explanation §19 and §24
leaned on.

### 29.2 What does separate them: the sign

Five assays from one paper, one selection experiment, all 71 nt:

| Janzen 2022 | `bhatt` | S3 | soft(1.0) | Evo 2 | NT |
|---|---|---|---|---|---|
| fam1a1 | −0.097 | −0.140 | −0.002 | +0.181 | +0.089 |
| fam1b1 | +0.085 | +0.149 | +0.324 | +0.085 | +0.102 |
| fam21 | **+0.276** | −0.234 | +0.099 | **−0.382** | +0.288 |
| fam22 | +0.114 | +0.065 | +0.003 | +0.008 | +0.125 |
| fam31 | **−0.411** | **−0.456** | **−0.351** | −0.226 | +0.176 |

`fam31` is not an assay where the folding ensemble is uninformative. **It carries as much
information as our best assays — pointing the opposite way.** |−0.411| exceeds the ribozyme mean of
+0.172 by a factor of two. The same holds for Evo 2 on `fam21` at −0.382. Within a single experiment
on a single molecule class, the sign of the structural signal is not stable.

The mechanism this suggests: `bhatt` is reference-free and measures how much a variant's ensemble
*differs from the wild type's*. A strong negative means variants that move away from the wild-type
ensemble are **fitter** — i.e. the wild type is not the optimum for the assayed function, so
disrupting its fold helps. That is entirely plausible for a ribozyme selected in vitro for one
function and then assayed under different conditions, and it is invisible to any amount of
additional evolutionary data.

### 29.3 This is exactly what few-shot is fixing

If the limitation were sign ambiguity rather than missing signal, then a handful of labels should be
worth far more on the inverted assays than elsewhere — because a few labels identify the sign
immediately, while no amount of label-free information does. That prediction holds:

    Spearman( few-shot fitted w_bhatt , the assay's true bhatt correlation ) = +0.622

| | mean few-shot gain |
|---|---|
| the 4 assays where `bhatt` is truly negative | **+0.3369** |
| the other 27 | +0.1113 |

**Three times the gain, on exactly the assays the diagnosis predicts.** `fam31` goes −0.188 → +0.390
with the posterior assigning it a negative folding weight (−0.068 against the global +0.126), and
`Tome_2014_GFP` goes −0.153 → +0.150. So the headline few-shot result of §20 is, mechanistically,
**the model learning which assays have inverted structural signal** — not generic fine-tuning.

### 29.4 The answer to the question that prompted this

Importing coevolutionary data from another source would not help, for a reason stronger than
availability:

1. For the in-vitro molecules there is no external source at all — they have no natural homologs
   because they never evolved, so no database or search tool can supply one.
2. More fundamentally, **the signal is not missing, so supplying more of it is not the fix.** The
   folding ensemble already carries large signal on `fam31`; the model cannot use it because it
   cannot determine the sign without labels. Coevolutionary data does not resolve sign either.
3. The only information that does resolve it is a small number of measurements from the target
   assay, which is precisely the few-shot setting, where the gain is already +0.1404 overall and
   +0.337 on the affected assays.

This reframes the project's limitation in a more useful way than §19 did, and it should be the
discussion's closing argument: **zero-shot structural prediction of RNA fitness is limited not by
how much structural signal exists, but by an unresolvable ambiguity in its direction.**

## 30. MechMix-ZS's benchmark gain is a mutation-count effect (2026-12-04)

The within-mutation-count form is a re-aggregation of the frozen predictions already produced in
§28, pre-registered in Amendment 10 AP; no model was refitted and no selection was repeated. The
run was re-executed only to dump per-variant predictions, which §28 had not saved.

### 30.1 The two models, ribozymes, within mutation count

| substitutions | 8 experts (primary) | 9 experts (+ MechMix-ZS) | best published | 9-expert rank |
|---|---|---|---|---|
| 1 | **+0.269** | +0.257 | +0.233 (EVmutation) | 1 |
| 2 | +0.184 | +0.176 | +0.209 (RNA-2Di) | 2 |
| 3 | +0.152 | +0.149 | +0.197 | 2 |
| 4 | +0.139 | +0.128 | +0.151 | 2 |
| 5 | +0.090 | +0.080 | +0.112 | 2 |
| 6 | **+0.111** | +0.095 | +0.111 | 2 |
| 7 | +0.082 | +0.070 | +0.123 | 9 |
| 8 | +0.065 | +0.056 | +0.142 | 9 |
| 9 | +0.010 | +0.015 | +0.093 | 23 |

**The nine-expert model is worse at eight of the nine counts.** Yet §28 showed it *improving* the
ribozyme category mean, 0.2386 → 0.2511. Both are true, and the contradiction is the finding.

### 30.2 Why: the mechanism term is linear in the mutation count

MechMix-ZS scores a variant as `b1·S + b2·Σ_{p∈M} q_p`. The fitted posteriors sit near 0.55–0.63
(§26), so the second term is approximately `0.58·b2·k` — **close to linear in the number of
substitutions `k`**. It therefore supplies a stronger mutation-count gradient, which is visible
directly in the predictions:

| substitutions | mean prediction, 8 experts | mean prediction, 9 experts |
|---|---|---|
| 1 | 0.467 | **0.589** |
| 4 | −0.051 | −0.053 |
| 8 | −0.215 | **−0.399** |
| range (1 → 8) | 0.682 | **0.988** |

The nine-expert model's predictions fall 45% more steeply with mutation count. Since more mutations
really are worse, that raises the *overall* per-assay Spearman — and contributes nothing once
variants are compared only against others carrying the same number of substitutions, which is what
the within-count tables do by construction.

**So MechMix-ZS's benchmark-scale ribozyme gain is substantially a mutation-count effect, not added
structural discrimination.** On development it beat its own `w = 0` count switch-off on 18 of 21
assays, so the position features do carry information there; that advantage does not survive to the
benchmark, where the within-count comparison removes the count prior entirely and the model is
worse than the baseline it was meant to improve.

### 30.3 Consequences

1. **The eight-expert model is confirmed as primary on the cleanest available metric**, not merely
   by the pre-registration rule invoked in §28.3. It is better within every mutation count but one.
2. **The headline within-count claim survives and belongs to the primary model.** At one
   substitution the eight-expert model scores **0.269**, first of all 29 published entries and ahead
   of EVmutation's 0.233. The cell rests on 17 molecules, the largest in the table.
3. **This is the third independent time the count confound has had to be removed by hand** — the
   count-controlled co-primary of Amendment 1 F, the out-of-scope control of §21, and now this. The
   benchmark's own decision to publish within-count tables is vindicated, and any claim in this
   project that rests on raw Spearman should be read next to its count-controlled twin.
4. It also explains §28's apparent paradox without appealing to the aptamer category alone: part of
   the "+0.0125 on ribozymes" was never structural signal.

## 31. Few-shot: the richer model class wins 20/20, and the labelled comparator settles the Evo 2 question (2026-12-04, Amendment 13)

`python scripts/fewshot_mechmix.py --split dev`. Registered in Amendment 13 before implementation,
including the admission that it breaks Amendment 12's "final modelling amendment" declaration.
Development assays only. Every model below is fitted on the same 10% of each assay and scored on
the same 90%, inside one script, so no comparison crosses a split boundary. `Pitt_2010` is dropped
(16 adaptation variants), leaving 20 assays.

### 31.1 All models, identical splits

| model | macro | Ribozyme | tRNA | Aptamer |
|---|---|---|---|---|
| `bhatt` alone — labels unusable | 0.2363 | 0.1511 | 0.2813 | 0.2764 |
| Evo 2 alone — labels unusable | 0.1662 | 0.0967 | 0.3850 | 0.0170 |
| **Evo 2 + mutation count, per assay** | **0.2757** | 0.2689 | 0.5008 | 0.0574 |
| 8 experts, per assay | 0.4140 | 0.3906 | 0.5585 | 0.2928 |
| MechMix-ZS fitted per assay | 0.4320 | 0.4115 | 0.5137 | 0.3707 |
| **MechMix-ZS + 8 experts** | **0.4664** | **0.4765** | **0.5715** | 0.3511 |

"Labels unusable" is not a slight: the only thing fittable to a single score is a monotone
transform, and Spearman is invariant to it, so for a one-column model the few-shot score *equals*
the zero-shot score by construction.

### 31.2 The comparator settles the comparison honestly

Giving Evo 2 the advantage it structurally lacks — a second feature, so that per-assay reweighting
can change the ranking — takes it from **0.1662 to 0.2757**. That is a large gain, and it confirms
the fairness concern was real: most of what a single published score gains from labels is the
mutation-count prior, which it cannot otherwise express.

It is still **0.4140** for our eight-expert pool and **0.4664** with the mechanism model: our method
reaches 69% higher than Evo 2 given the same labels, the same features budget in spirit, the same
splits and the same evaluation sets. The few-shot claim therefore no longer rests on "Evo 2 could
not use labels". It survives the strongest version of that objection.

### 31.3 The richer model class is accepted, and the combination is unanimous

| | macro | vs 8 experts | assays improved |
|---|---|---|---|
| MechMix-ZS alone | 0.4320 | +0.0180 | 10/20 |
| **MechMix-ZS + 8 experts** | **0.4664** | **+0.0524** | **20 of 20** |

Alone it is accepted but shaky — a 10/20 split means the macro gain comes from large wins on a
minority (`fam22` +0.20, `fam31` +0.24, `Kobori_2016_osa` +0.15) rather than from broad improvement.
**In combination it improves every single assay**, which is the result that matters and the only
unanimous sweep in the project besides §20.

Note what this says against §30. In **zero-shot** the mechanism model's apparent gain was a
mutation-count artifact that vanished within counts. In **few-shot**, where `q_p` is fitted for the
target assay rather than amortized onto generic covariates, the model is genuinely better — and the
assays it helps most are exactly the ones §29 identified as sign-inverted. Fitting positions on the
target assay is what the zero-shot amortization could not approximate.

### 31.4 Scope

Development only. Amendment 13 AZ requires separate explicit approval before either model is run
against the 31-assay benchmark, and neither touches the held-out assays. The few-shot setting has
no published leaderboard, so none of these numbers is a ranking claim; the comparator is our own
implementation of a published model, stated as such.

## 32. Few-shot on all 31 assays: the development result replicates (2026-12-04, Amendment 13)

`python scripts/fewshot_mechmix.py --split all`. Authorized by Ege on 2026-12-04, as Amendment 13 AZ
requires. `Pitt_2010` is dropped again (162 variants, 16 in its adaptation set), leaving 30 assays.
All models fitted on the same 10% of each assay and scored on the same 90%.

| model | macro | Ribozyme | tRNA | Aptamer |
|---|---|---|---|---|
| `bhatt` alone — labels unusable | 0.1917 | 0.1777 | 0.2812 | 0.1162 |
| Evo 2 alone — labels unusable | 0.1891 | 0.0686 | 0.3891 | 0.1098 |
| **Evo 2 + mutation count, per assay** | **0.3270** | 0.2814 | 0.5004 | 0.1991 |
| 8 experts, per assay | 0.4254 | 0.4258 | 0.5573 | 0.2930 |
| MechMix-ZS fitted per assay | 0.4439 | 0.4512 | 0.5095 | 0.3709 |
| **MechMix-ZS + 8 experts** | **0.4897** | **0.5124** | 0.5652 | 0.3915 |

### 32.1 Both registered tests replicate

| | development (20 assays) | **benchmark (30 assays)** |
|---|---|---|
| MechMix-ZS alone, vs 8 experts | +0.0180, 10/20 | +0.0185, 16/30 |
| **MechMix-ZS + 8 experts** | **+0.0524, 20/20** | **+0.0643, 28/30** |
| Evo 2 + count comparator | 0.2757 | 0.3270 |

The combination's advantage is slightly *larger* at benchmark scale than on development, and the
direction and rough magnitude of every row carries over. MechMix-ZS alone remains the weaker form
(16 of 30 is close to a coin flip); the gain belongs to the combination, as on development.

### 32.2 What the comparator establishes

Evo 2 given labels and a mutation-count feature reaches **0.3270**, up from 0.1891 alone. So the
fairness objection was substantive — most of what a single published score gains from labels is the
count prior it cannot otherwise express — and it has now been granted in full. Our eight-expert pool
still reaches 0.4254 and the mechanism model 0.4897, **50% above the labelled comparator**, on
identical splits and identical evaluation variants.

The few-shot claim therefore stands in its strongest form: not "Evo 2 cannot use labels", but
"Evo 2 can use labels, here is its score when it does, and the ensemble-based model is half again
better".

### 32.3 Few-shot repairs the category that zero-shot cannot

Aptamers go from **0.0155 zero-shot (§23) to 0.3915**, and ribozymes from 0.2386 to 0.5124. This is
§29's diagnosis confirmed at benchmark scale: the limitation of the zero-shot model is not absent
structural signal but unresolved *direction*, and a small number of labels resolves it. The category
that sank every zero-shot refinement — two assays, one of them unpredictable by any expert — becomes
the second-best category once the model can see ten percent of its measurements.

### 32.4 Scope, stated plainly

- The few-shot setting has **no published leaderboard**, so none of these numbers is a ranking claim.
- The comparator is **our implementation** of Evo 2 plus a count feature, not a published baseline.
  No fitness-fine-tuned language model has been published for this benchmark, and a fine-tuned Evo 2
  might do better than the comparator here.
- These numbers must never be placed beside the zero-shot leaderboard figures of §23 or §28.
- `Pitt_2010` is excluded for insufficient adaptation data, so this is 30 of 31 assays.

## 33. The few-shot comparisons are PAIRED, and all of them resolve (2026-12-04)

Every zero-shot comparison in this project is unpaired and therefore conservative: RNAGym publishes
category aggregates only, never per-assay values, so our interval can only be checked against a
fixed constant (§17.2, §23.2). That is why the macro claim never resolves.

The few-shot comparison does not have that limitation. Both models were computed here, assay by
assay, on identical splits, so assay difficulty cancels and a **paired** cluster bootstrap over
family groups is available. 30 assays, 20,000 resamples, stratified as everywhere else.

| comparison | means | paired difference | 95% CI | wins | p |
|---|---|---|---|---|---|
| **ours vs labelled Evo 2** | 0.4897 vs 0.3270 | **+0.2118** | **[+0.0738, +0.3350]** | 27/30 | 8e-07 |
| MechMix-ZS + 8 vs 8 experts | 0.4897 vs 0.4254 | +0.0795 | [+0.0358, +0.1303] | 28/30 | 1e-07 |
| 8 experts vs labelled Evo 2 | 0.4254 vs 0.3270 | +0.1323 | [+0.0294, +0.2067] | 24/30 | 4e-05 |
| ours vs folding alone | 0.4897 vs 0.1917 | +0.3257 | [+0.2557, +0.3654] | **30/30** | 2e-09 |
| ribozymes only, ours vs labelled Evo 2 | 0.5124 vs 0.2814 | +0.2310 | [+0.1620, +0.2983] | 23/25 | — |

**Every interval excludes zero.** These are the only statistically resolved head-to-head
comparisons in the project. Three things follow:

1. **The few-shot advantage over a labelled Evo 2 is established, not merely observed.** The
   comparator was built specifically to remove the "a single score cannot use labels" objection, it
   gained 0.1891 → 0.3270 from that treatment, and the remaining gap is +0.2118 with an interval
   clear of zero on 27 of 30 assays.
2. **The mechanism model earns its place independently of the expert pool.** +0.0795 over the eight
   experts with the interval excluding zero and 28 of 30 assays improving, which is a stronger
   statement than §32's macro difference alone.
3. **The contrast with the zero-shot results is methodological, not substantive.** The same
   underlying advantage is unresolvable zero-shot and decisively resolved few-shot, because one
   setting permits a paired test and the other does not. That is worth saying in the discussion:
   several of this benchmark's open questions are unanswerable at present simply because per-assay
   predictions are not published.

Caveat unchanged from §32.4: the comparator is our implementation, no published few-shot baseline
exists, and a fitness-fine-tuned language model might do better than the comparator used here.

## 34. A reproducibility bug in the few-shot split, and what fixing it revealed (2026-12-04)

### 34.1 The bug

Two runs of an unchanged model disagreed in the third decimal (8 experts 0.4140 then 0.4064). The
cause is in `scripts/fewshot.py`:

    rng = np.random.default_rng(SEED + (abs(hash(assay)) % 100_000))     # WRONG

**Python randomizes `hash()` for strings per process.** So Amendment 7's "pre-declared random 10%,
seed 562, fixed per assay" produced **a different split on every run**, and none of the few-shot
numbers in §20, §31, §32 or §33 could be reproduced by re-running the script.

`tests/test_fewshot.py` had a test named "...and reproducible" that passed throughout, because it
compared two calls *inside one process*, where the hash is stable. The test was checking the wrong
invariant. It is replaced with one that runs the split in three subprocesses under different
`PYTHONHASHSEED` values and requires identical output; it fails against the old code.

Fixed by seeding from a stable digest (`hashlib.md5` of the assay name). Verified identical across
processes.

**Severity.** The conclusions were never at risk — the paired differences are large and nearly
unanimous, and a resampled split moves the macro by less than 0.01 — but "pre-declared split" was
not true as implemented, and that had to be found before the write-up, not after.

### 34.2 Turning it into a better analysis: five replicate splits

A single arbitrary split was always the weaker design. With the split now reproducible, the whole
comparison is repeated over **five independent 10%/90% splits** (seeds 562, 1001, 2002, 3003, 4004),
development assays:

| model | mean | min | max |
|---|---|---|---|
| mutation count alone | 0.2588 | 0.2545 | 0.2645 |
| `bhatt` alone | 0.2368 | 0.2357 | 0.2374 |
| Evo 2 alone | 0.1676 | 0.1662 | 0.1703 |
| RNA-ERNIE + count | 0.2511 | 0.2368 | 0.2740 |
| Evo 2 + count | 0.2671 | 0.2414 | 0.2777 |
| **folding + count** | **0.3327** | 0.3206 | 0.3377 |
| 8 experts | 0.4135 | 0.3921 | 0.4256 |
| **MechMix-ZS + 8 experts** | **0.4756** | 0.4537 | 0.5095 |

MechMix-ZS + 8 experts beats the eight-expert pool by **+0.0621 on average, range +0.0505 to
+0.0839, accepted in 5 of 5 replicates**, winning 18–20 of 20 assays each time. The §31 acceptance
is not an artifact of one split.

### 34.3 The controlled contrast this makes possible

Adding the mutation-count baseline — which no earlier table had — gives the cleanest comparison in
the project, because every model is then measured by **what it adds over counting substitutions**:

| signal added to mutation count | gain |
|---|---|
| **folding ensemble (`bhatt`)** | **+0.0739** |
| Evo 2 (40B) | +0.0083 |
| RNA-ERNIE | −0.0077 |

**Over the same trivial baseline, the folding ensemble adds roughly nine times what Evo 2 adds, and
RNA-ERNIE adds nothing at all.** Two further points fall out of the same table:

1. **Mutation count alone (0.2588) beats every single pretrained language model** in this setting,
   and beats `bhatt` alone (0.2368). Any published number not controlled for mutation count should
   be read against that.
2. Evo 2's apparent jump from 0.1676 to 0.2671 when given labels is therefore **almost entirely the
   count feature, not the model** — it gains 0.0083 of its own. The labelled comparator of §31 was
   fair, and this decomposition says precisely why it was necessary.

### 34.4 Outstanding

The benchmark-set numbers in §32 and §33 were computed under the unreproducible split and must be
regenerated with the fixed one before they appear in the write-up. The development conclusions
above are unaffected, and the 5-replicate design replaces the single-split design going forward.

## 35. The benchmark re-run with the fixed split: one headline survives, one does not (2026-12-04)

Regenerated under the reproducible split of §34, three replicates (seeds 562, 1001, 2002), 30 of
31 assays (`Pitt_2010` excluded for having 16 adaptation variants).

| model | mean | min | max |
|---|---|---|---|
| mutation count alone | 0.1883 | 0.1793 | 0.1942 |
| folding alone | 0.1900 | 0.1898 | 0.1901 |
| Evo 2 alone | 0.1922 | 0.1895 | 0.1936 |
| RNA-ERNIE + count | 0.2918 | 0.2457 | 0.3239 |
| Evo 2 + count | 0.2974 | 0.2711 | 0.3249 |
| folding + count | 0.3199 | 0.2692 | 0.3468 |
| 8 experts | 0.4110 | 0.3925 | 0.4229 |
| latent-mechanism model | 0.4258 | 0.3972 | 0.4502 |
| **mechanism + 8 experts** | **0.4716** | 0.4474 | 0.4951 |

### 35.1 What replicates

Paired cluster bootstrap over family groups, registered seed 562:

| comparison | difference | 95% CI | wins | p |
|---|---|---|---|---|
| **ours vs labelled Evo 2** | **+0.2152** | **[+0.1145, +0.2987]** | 27/30 | 1e-06 |
| **mechanism model vs 8 experts** | **+0.0745** | **[+0.0408, +0.1230]** | 27/30 | 3e-07 |
| folding adds over count alone | +0.0853 | [+0.0335, +0.3342] | 27/30 | 4e-06 |
| Evo 2 adds over count alone | +0.0816 | [+0.0030, +0.3702] | 20/30 | 5e-03 |

Both headline claims survive the split fix and are, if anything, slightly stronger than the §32/§33
versions computed under the unreproducible split.

### 35.2 What does NOT replicate: the "nine times" contrast

§34.3 reported that over the mutation-count baseline the folding ensemble adds +0.0739 against Evo
2's +0.0083 — nine times as much. **On the benchmark that contrast disappears:**

| signal added to mutation count | development (20 assays) | **benchmark (30 assays)** |
|---|---|---|
| folding ensemble | +0.0739 | +0.1316 |
| Evo 2 (40B) | +0.0083 | +0.1091 |
| ratio | **8.9x** | **1.2x** |

and the direct paired test is unambiguous:

    folding+count vs Evo2+count:  +0.0037  [-0.0435, +0.1131]  17/30  p 0.64  INCLUDES 0

**On the full benchmark, folding and Evo 2 contribute statistically indistinguishable amounts over
the mutation-count baseline.** The nine-fold figure was a property of the development subset, whose
composition differs sharply: there, mutation count alone scores 0.2588 and Evo 2 alone 0.1676, while
on the benchmark count (0.1883), folding (0.1900) and Evo 2 (0.1922) are within 0.004 of each other.

**This claim is withdrawn.** It was generated on development, which is the correct place to generate
hypotheses, and it failed its benchmark test, which is the correct place to kill them. It must not
appear in the write-up or the talk, and `fig4` is rebuilt from the benchmark replicates with a title
that states what is actually true.

### 35.3 What this leaves

The defensible few-shot claims are the two that replicate: the combined model beats a labelled Evo 2
baseline by +0.2152 with the interval clear of zero on 27 of 30 assays, and the latent-mechanism
model earns its place over the expert pool by +0.0745, also clear of zero on 27 of 30. Both are
paired tests on identical splits, which remains the only setting in this project where a
head-to-head comparison can be resolved at all.

What cannot be claimed is a specific multiple by which folding beats a language model at
contributing information. Both add real signal over counting substitutions; the benchmark cannot
separate how much.

## 36. Ensemble-coupled epistasis (Approach 2): declined, with a conditional finding worth keeping (2026-12-04, Amendment 14)

`python scripts/coupling_scores.py --split dev && python scripts/eval_coupling.py --split dev`.
Registered in Amendment 14 before implementation, including the switch-off that decides it.

**Motivation.** Every expert in the pool is additive over positions, yet **99.4% of benchmark
variants carry two or more substitutions**, and every model ahead of us has a pairwise term:
EVmutation is a Potts model whose couplings are fitted to an MSA, RNA-2Di sums dinucleotide odds.
Those couplings need homologs. The Boltzmann ensemble supplies a coupling matrix that does not —
the wild type's base-pair probability matrix `P_ij`. This asks whether physics-derived couplings
recover the epistasis signal evolutionary couplings provide.

### 36.1 The result: declined

| pool | development macro |
|---|---|
| base, 8 experts | **0.2853** |
| + `pair_break` (first order) | 0.2764 (−0.0090) |
| + `pair_break` + `pair_comp` (the claim) | 0.2776 (+0.0013 over break) |

The registered switch-off is the last row against the second: **+0.0013, improving 10 of 21
assays.** Declined. `pair_break` on its own also *hurts* — it is largely redundant with `bhatt`
(standalone Spearman +0.153 against bhatt's +0.172) and spends a parameter to say the same thing.

### 36.2 Why, and the finding that survives

The compensatory term is **structurally rare**. It fires only when two mutated positions pair with
each other *and* jointly keep the pair canonical, and random-mutagenesis libraries almost never
contain such variants: it is non-zero on 10.6% of development variants overall, and on **0% in 6 of
21 assays**, under 1% in five more.

But where it does fire, it works:

| | mean Spearman |
|---|---|
| `pair_comp` over **all** variants | **−0.018** |
| `pair_comp` within the variants where it is non-zero (12 assays, >30 such variants each) | **+0.157** |

with per-assay values up to +0.43 (`Kobori_2016_osa`), +0.42 (`Roberts_2023_hh`) and +0.22
(`McRae_2024_t1`). So **compensatory epistasis is detectable from the folding ensemble alone, with
no alignment, and it predicts fitness among the variants it applies to — there are simply too few
of them to move an assay-level correlation.**

### 36.3 What this says about the gap to EVmutation

This was the most direct attempt to close that gap, and it rules out the obvious explanation.
EVmutation's advantage is **not** that it captures compensatory pairs that we miss: those pairs are
scarce in these libraries, and when we score them from the ensemble we do about as well as the
overall correlations would suggest. Whatever EVmutation gains from its MSA, it gains on ordinary
variants rather than on the epistatic tail.

Approach 2 is therefore reported as built, tested, and declined on development, with the
conditional result above as the part worth keeping. Eight pre-registered refinements have now been
tested; one was accepted in the few-shot setting and the rest declined.

## 37. Aim 2's interpretation result cannot be extended beyond one assay (2026-12-05)

Aim 2 has two pre-registered halves: the full model must predict held-out variants better than its
switch-offs, **and** its beyond-fold labels must be enriched for known functional nucleotides. The
first half fails on held-out (§14.1, +0.030, interval includes zero). The second passes decisively
on glmS — the 7 residues within 4 Å of GlcN6P against the other 57 positions, one-sided
Mann-Whitney **p = 0.0026, AUROC 0.81**, median beyond-fold effect 0.93 against 0.16, with no site
annotation entering the fit (§14.4).

That is the project's most biologically interesting result and it rested on one assay, so the
obvious move was to add the three tRNA anticodons, which the registry already annotates. The
existing pooled test gives p = 0.015 but, as §13 records, only `Li_2016` contributes: MechMix takes
variants with at most two substitutions, and the other two libraries have none at the anticodon.

§26 removed that restriction for ranking — dropping the monotone readout makes the mean-field
expectation exact at any mutation count — so the natural extension was to refit the attribution
model on all variants. **It would gain nothing.** Counting variants that touch an anticodon position
at *any* mutation count:

| assay | anticodon positions | variants touching them (any count) | with ≤2 substitutions |
|---|---|---|---|
| Domingo_2018_tRNA | 32, 33, 34 | **0** | 0 |
| Guy_2014_tRNA | 35, 36, 37 | **0** | 0 |
| Li_2016_tRNA | 32, 33, 34 | 10,021 | 1,001 |

The limitation is the libraries, not the model. Two of the three tRNA scans never mutate the
anticodon at all, which is unsurprising — the anticodon defines which tRNA the molecule is, so
mutating it changes the identity of the thing being assayed rather than damaging it.

**Consequence for the write-up.** The unsupervised recovery of functional sites is reported as what
it is: decisive on glmS (p = 0.0026, AUROC 0.81, held-out) and supported by `Li_2016`'s anticodon
(p = 0.015, 3 positions), with the explicit statement that no further test is possible in RNAGym
because no other assay in the benchmark carries both structural annotations and mutations at the
annotated positions. That is a limitation of the benchmark, and worth saying: **a deep mutational
scan cannot validate a functional-site model at positions it never mutates.**

## 38. The one-bit hypothesis: how many measurements buy the sign? (2026-12-05, Amendments 15 and 16)

`python scripts/one_bit.py`. Both rules were registered before being computed; the gated rule of
Amendment 16 was registered after seeing the bare-sign numbers and before computing the gated ones.

**The question.** §29 showed the assays this model fails are assays where folding is *inverted*,
not uninformative, and §30 priced that bit: an oracle supplying only the **sign** of our prediction
per assay is worth **+0.0524** macro — four times any of nine modelling refinements, and 37% of the
entire zero-shot-to-few-shot gap. If one bit per assay is the binding constraint, then 10% of an
assay (thousands of measurements) is an extravagant way to buy it.

A new setting, **label-light**: `n` random measured variants used *only* to choose a sign in
{−1,+1}. **Nothing is refitted at any budget.** Scored on the variants not drawn; 20 replicate
draws per assay and budget; the frozen Amendment 6 AA predictions throughout.

| n | no flip | bare sign | gated sign | oracle | bare % of gap | gated % |
|---|---|---|---|---|---|---|
| 5 | 0.2446 | **0.1622** | 0.2366 | 0.2967 | **−158%** | −15% |
| 10 | 0.2448 | 0.2084 | 0.2504 | 0.2966 | −70% | 11% |
| 20 | 0.2448 | 0.2528 | 0.2558 | 0.2967 | 16% | 21% |
| 50 | 0.2448 | 0.2729 | 0.2622 | 0.2968 | 54% | 34% |
| 100 | 0.2455 | 0.2815 | 0.2699 | 0.2964 | 71% | 48% |
| 200 | 0.2497 | **0.2982** | 0.2886 | 0.2994 | **98%** | 78% |

### 38.1 Both registered criteria fail

**Amendment 15 CD required 50% of the gap at n = 20. It recovers 16%. Refuted.**

Worse, and this is the interesting part: **at 5 and 10 measurements a bare sign is actively
harmful** — worse than never flipping at all. The reason is an asymmetry. A correct flip gains
about `2|rho|` on that assay and an incorrect one loses the same, so with the sign wrong 28% of the
time at n = 5 the expected value is negative. Sign accuracy runs 72% at n = 5 to 96.5% at n = 200.

**Amendment 16 CG required the gated rule to be monotone and never worse than not flipping. At
n = 5 it scores 0.2366 against 0.2446. Refuted too, though narrowly.**

The gate does what it was designed to do at the small budgets where the bare rule is catastrophic
(−15% instead of −158% at n = 5; +11% instead of −70% at n = 10), and it pays for that by being too
conservative later, reaching 78% of the gap at n = 200 where the bare rule reaches 98%. A fixed
90% posterior threshold is simply the wrong operating point at both ends; a budget-dependent
threshold would do better and is **not** tested here, because choosing it on these data is the
tuning the pre-registration exists to prevent.

### 38.2 What survives, and it is worth stating

The strong form of the hypothesis is dead and the weak form is supported:

> **200 measurements recover 98% of what an oracle sign provides.** For the largest assay in the
> benchmark that is 0.13% of the library, and against the 10% few-shot protocol it is roughly 1–2%
> of the labels for about 36% of the full few-shot gain.

And the practical warning is as useful as the headline: **below about 20 measurements, estimating
the sign and acting on it is worse than ignoring it.** A protocol that says "measure a few variants
and check whether your structural predictor points the right way" is sound only above a budget most
people would not think to check.

### 38.3 Why this matters beyond this project

The zero-shot/few-shot dichotomy in variant-effect prediction treats the target assay as either
unavailable or available at 10–20%. These numbers say the useful axis is different: for a
structural predictor the dominant quantity is **one bit per assay**, it costs on the order of a
hundred measurements, and it is cheap relative to the thousands that a conventional few-shot
protocol consumes. Nothing in the setting is specific to RNA.

## 39. Tuning the sign threshold is worse than not tuning it (2026-12-05, Amendment 17)

The threshold `z*` was selected by nested leave-one-family-group-out over the 15 family groups, the
same scheme used for every hyperparameter since Amendment 6 AA, with both earlier rules nested in
the grid (`z* = 0` is Amendment 15's bare sign, `z* = -1.28` Amendment 16's fixed gate).

| n | no flip | bare (z*=0) | fixed −1.28 | **selected out of fold** | oracle | z* chosen |
|---|---|---|---|---|---|---|
| 5 | 0.2446 | 0.1622 | 0.2366 | **0.2414** | 0.2967 | −2.33 in 11/15 |
| 10 | 0.2448 | 0.2084 | 0.2504 | **0.2352** | 0.2966 | −1.64 in 7/15 |
| 20 | 0.2448 | 0.2528 | 0.2558 | **0.2478** | 0.2967 | −0.84 in 13/15 |
| 50 | 0.2448 | **0.2729** | 0.2622 | **0.2388** | 0.2968 | 0.00 in 14/15 |
| 100 | 0.2455 | 0.2815 | 0.2699 | 0.2606 | 0.2964 | −0.52 in 13/15 |
| 200 | 0.2497 | 0.2982 | 0.2886 | 0.2980 | 0.2994 | −0.84 in 12/14 |

**Refuted on both criteria.** The selected rule is worse than the better fixed rule at every budget
except 200, and at n = 10 and n = 50 it is worse than not flipping at all.

**Why, and it is the same lesson as §25 and §28.** The quantity being selected on is a macro whose
sensitivity to the threshold comes almost entirely from the **four** inverted assays of §29. The
selection therefore has an effective sample size of about four, its variance swamps the benefit,
and the chosen `z*` wanders from −2.33 to 0.00 across budgets with no stable pattern. Tuning a
decision threshold needs more units of the thing being decided than this benchmark contains.

### 39.1 Three registered rules, three refutations, one piece of advice

Amendments 15, 16 and 17 proposed a bare sign, a fixed confidence gate and a tuned gate. All three
failed their registered criteria. What they establish jointly is simple and usable:

> Use the **bare sign**, and only above roughly **50 measurements**. Below about 20 it is worse than
> ignoring the sign entirely. Do not tune the threshold — on a benchmark with this few inverted
> assays, tuning loses to not tuning.

At n = 200 the bare sign recovers **98%** of what an oracle provides, which is 0.13% of the largest
library and one to two per cent of what a 10% few-shot protocol consumes, for about 36% of the full
few-shot gain. That exchange rate, and the danger zone beneath it, is the contribution.

## 40. The site-recovery result cannot be extended with structural contacts (2026-12-05, Amendments 18 and 19)

Two attempts to generalise Aim 2's best finding — MechMix's beyond-fold labels recovering the glmS
ligand contacts with no annotation in the fit (held-out, p = 0.0026, AUROC 0.81) — beyond the one
assay it rests on. Four benchmark assays have solved structures; three had never been used, and all
three are development assays with existing fits, so nothing was refitted.

### 40.1 Amendment 18: refuted, and uninformative

Label: any heavy atom within 4.0 Å of a non-adjacent, non-base-paired residue.

| assay | PDB | contacts vs others | p | AUROC |
|---|---|---|---|---|
| `Guy_2014_tRNA` | 1EHZ | — | — | dropped, no sequence match |
| `McRae_2024_5tu` | 8T2P | 136 vs 15 | 0.636 | 0.47 |
| `McRae_2024_t1` | 8T2P | 120 vs 15 | 0.999 | 0.25 |
| pooled | | 256 vs 30 | 0.996 | 0.36 |

Refuted on both registered criteria. **But the label marks about 90% of positions**, so the test
had almost no power: a non-significant result from a near-constant annotation is uninformative,
not negative. The glmS test discriminates because ligand contacts are 7 of 64 positions.

### 40.2 Amendment 19: the gate refused to run the test

Registered before recomputing: base-base contacts only (ring and exocyclic atoms, no sugar or
phosphate), 3.5 Å, with an **interpretability gate** requiring the label to mark 5–50% of positions,
checked before the test and without touching `q_site`.

| assay | labelled tertiary | outcome |
|---|---|---|
| `McRae_2024_5tu` | **67%** | excluded by the gate |
| `McRae_2024_t1` | **82%** | excluded by the gate |
| `Guy_2014_tRNA` | — | dropped, 1EHZ is heavily modified and did not map |

Tightening the definition barely moved the base rate, for a structural reason: in a compactly
folded RNA almost every base stacks on or contacts some residue that is neither its neighbour nor
its secondary-structure partner. **Distance-based contact labels are not selective enough to serve
as functional-site annotations on RNA**, whatever the cutoff.

### 40.3 Conclusion, and the limitation it exposes

The glmS result stands as a **single-assay finding** and cannot be extended within this benchmark:
only 4 of 29 ncRNA assays have a solved structure, two of those share one structure and yield
near-vacuous contact labels, one cannot be mapped, and the only intrinsically selective functional
annotation anywhere in the benchmark is the glmS ligand site. Together with §37 — two of three tRNA
libraries never mutate the anticodon — the position is:

> **RNAGym cannot currently validate a functional-site model.** It contains one assay with a
> selective functional annotation and mutations at the annotated positions. Everything else either
> lacks annotations, lacks mutations where the annotations are, or has annotations so dense they
> cannot discriminate.

That is a concrete, checkable limitation of the benchmark, derived from four separate attempts to
work around it, and it is worth stating as a finding rather than an apology. It also says what a
future benchmark would need: per-assay functional-site annotations that are sparse, and libraries
that actually mutate those positions.

## 41. EXTERNAL REPLICATION: Aim 1 holds on nine assays outside RNAGym (2026-12-05, Amendment 20)

`python scripts/external_nabench.py --workers 16`. Registered before any score was computed on
these data, including the exclusion of the Townshend aptamers.

Every result in this project has lived on RNAGym. NABench (arXiv 2511.02888) releases nine ribozyme
mutational scans absent from our 31 — `Rachapun_2022_L1`–`L8`, 35 nt, 40,824 variants, a median of
2–13 substitutions from a wild type that is itself in the library. **Nothing is fitted:** `bhatt`
has no free parameters, so this is the frozen Foundation score of §12 applied to new data.

### 41.1 The registered test passes, unanimously

| comparison | mean difference | 95% CI | wins |
|---|---|---|---|
| **`bhatt` − S1 (stability)** | **+0.2239** | **[+0.1741, +0.2722]** | **9/9** |
| **`bhatt` − S4 (ΔMFE)** | **+0.2395** | **[+0.1918, +0.2865]** | **9/9** |
| `bhatt` − mutation count | **−0.1101** | [−0.1473, −0.0640] | 1/9 |

| | mean over the nine |
|---|---|
| `bhatt` | **+0.2474** |
| `bhatt`, count-controlled | **+0.1366** |
| RNAGym ribozymes, for reference | +0.1724 (count-controlled 0.1178) |

**Aim 1 replicates.** The reference-free ensemble score beats both of its pre-registered switch-offs
on every one of nine unseen assays, with intervals clear of zero, and its mean of 0.2474 is *higher*
than the 26-assay RNAGym ribozyme mean of 0.1724. After removing the mutation-count confound it is
+0.1366, again above the in-benchmark 0.1178. The central claim of this work is not an artifact of
one benchmark.

### 41.2 The honest half: mutation count beats it here

On raw Spearman, mutation count alone averages ~0.35 and **beats `bhatt` on 8 of 9 assays**. That is
consistent with everything §30, §34 and §35 established and with the libraries themselves: median
substitution counts run from 2 to 13, so counting mutations is highly predictive. It is why the
count-controlled figure, not the raw one, is the number to quote — and that figure is positive,
substantial, and above the in-benchmark value.

### 41.3 What could not be tested, recorded before the numbers were seen

The five `Townshend_2015_*nt_aptamer` assays were **excluded in advance**. Their variants are
randomized 50-nt windows — mutant strings of the form `N13G,N14G,...`, 4 to 42 differences each,
with no wild type in the library — and every score in this project is wild-type-relative, so none
is defined there. This cost the aptamer category, the one the project most needs (§28, §40), and it
is a loss rather than a choice. The remaining NABench ncRNA assays are SELEX rounds whose data the
repository states is not yet released.

### 41.4 Scope

Nine assays from one publication are not nine independent observations; the interval above is over
assays, not over laboratories, and the write-up must say so. The comparison is also physics-only:
the language-model experts are precomputed per variant in RNAGym and cannot be evaluated on new
sequences, so the eight-expert model and MechMix-ZS were not run here. What replicates is Aim 1 —
the claim that a Boltzmann folding ensemble predicts mutational effects without fitness data.

## 42. The six language models contribute +0.0005 (2026-12-05)

`python scripts/ablate_lms.py`. Development assays only, identical nested out-of-fold procedure,
nested expert pools. Reported for interpretation; the registered headline model of §17/§23 is
unchanged whatever this shows.

An ensemble taking six published language models as inputs invites the charge that the work is a
pipeline rather than a contribution. The ablation answers it:

| expert pool | macro | count-controlled |
|---|---|---|
| folding only (`bhatt`) | 0.2342 | 0.1466 |
| **folding + covariance model — no language model** | **0.2849** | **0.1840** |
| the six language models only | 0.2147 | 0.0532 |
| folding + language models | 0.2674 | 0.1289 |
| all eight (the published model) | 0.2853 | 0.1542 |

**The six pretrained language models add +0.0005 to the macro.** On the count-controlled metric
they actively *hurt*: 0.1840 without them against 0.1542 with them, so once the mutation-count
prior is removed the language models are a net negative.

Three consequences.

1. **The model is not a pipeline over other people's networks.** Its performance is carried by two
   classical, interpretable probabilistic components — a Boltzmann folding ensemble computed with
   McCaskill's algorithm, and an Infernal covariance model, which is a stochastic context-free
   grammar. The language models are nearly inert passengers, which is consistent with their fitted
   weights (+0.040 for Evo 2, and *negative* for Evo 1 and GenSLM).
2. **It sharpens the headline claim.** A two-expert model with no pretrained network anywhere
   reaches 0.2849 on development against the eight-expert 0.2853, and the latent-mechanism model of
   §26 reaches **0.2959–0.3004 standalone**, above both, using only folding and label-free position
   covariates. The project's best configurations contain no language model at all.
3. **It does not change what is reported.** The benchmark numbers of §23 and §28 were produced by
   the registered eight-expert model and stand as they are. Dropping the language models now, after
   seeing this, would be selection on results; the ablation is reported as an interpretation of the
   published model, and the simpler pool is noted as a finding rather than promoted to headline.

The write-up should therefore describe the contribution as a folding-ensemble model with an
evolutionary covariance term, state that six pretrained language models were included and measured
to contribute +0.0005, and treat that measurement as a result about language models on structured
RNA rather than as a detail of our architecture.

## 43. The competing-conformation test could not be implemented (2026-12-05, Amendment 21)

Amendment 21 proposed the one remaining way to rescue Aim 3's distal result: the proposal states
the mechanism as *"mutation A damages the functional fold by stabilizing a competing pairing, and
mutation B destabilizes that competing pairing"*, so the right statistic is the interaction in the
**competing** fold, not in agreement with the functional one. The test was registered, and then
failed three times for computational reasons, none of them scientific:

1. **Stochastic traceback is unavailable.** `RNA.pbacktrack()` returns `None` and `pbacktrack(n)`
   an empty tuple in this ViennaRNA 2.7.2 build, for a minimal sequence with a valid partition
   function, with and without `OPTION_PF`. Sampling appears compiled out.
2. **Deterministic enumeration is infeasible.** `fc.subopt` within the registered 5 kcal/mol window
   (Amendment 21 CX) did not complete in 10 minutes on the first 72-nt assay. The number of
   structures in that window grows combinatorially and the development set includes a 425-nt assay.
3. **Forbidding the reference pairs collapses the fold.** `fc.hc_add_bp(i, j, ...)` with every
   non-pairing context yields the open chain — zero base pairs, ΔG 0.00 — so the constraint is
   acting on the positions rather than on the specific pairs in this build.

`scripts/competing_fold.py` is kept, non-functional, as the record of the attempt.

**The distal-rescue conclusion therefore stands as it was, and it is a well-powered null rather than
an absence of evidence.** On development there are 2,140 rescue events of which only 61 (2.9%) are
pair-restoring, so roughly 2,079 are distal, and every predictor sits at chance on them:

| predictor | distal AUROC | pair-restoring AUROC |
|---|---|---|
| ensemble interaction | 0.510 | **1.000** |
| ΔMFE | 0.489 | 0.908 |
| Evo 2 | 0.488 | 0.621 |

With ~2,000 events this is not underpowered. The honest statement for the write-up is:

> Compensatory rescue that restores a broken base pair is predicted essentially perfectly by the
> folding ensemble. Rescue that acts at a distance is at chance, for our model and for Evo 2 alike,
> on around 2,000 events. One alternative statistic — the interaction in the competing
> conformation, which is the mechanism the proposal names — was pre-registered but could not be
> computed in this environment, so distal rescue is reported as untested in that form rather than
> as definitively unpredictable.

That last clause matters. The claim is "not predictable by the two statistics we could compute",
not "not predictable in principle", and the untested alternative is named so that someone can run
it with a ViennaRNA build that supports stochastic backtracking.
