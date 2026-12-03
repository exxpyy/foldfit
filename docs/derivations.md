# Derivations

Each method used in FOLD-FIT, in plain math, with the BE562 concept it builds on.

## 1. The folding ensemble is a probability distribution (DP / forward algorithm)

For a sequence x, the nearest-neighbour (Turner 2004) model assigns every secondary structure s a free energy E(s, x). The Boltzmann distribution over structures is

  P(s | x) = exp(−E(s, x)/RT) / Z(x),  where Z(x) = Σ_s exp(−E(s, x)/RT), and RT = 0.6163 kcal/mol at 37 °C.

- **Z is a marginal likelihood.** It sums over the hidden variable (the structure), exactly as the forward algorithm sums over hidden state paths in an HMM.
- **McCaskill's algorithm computes it by dynamic programming.** The energy decomposes over loops, so Z of an interval [i, j] is assembled from Z of sub-intervals. This takes O(N³) time, compared with O(N) for an HMM, because structures are nested intervals rather than left-to-right paths (an SCFG's "inside" algorithm).
- **Base-pair probabilities are posterior marginals.** P(i·j | x) = Σ_{s ∋ (i,j)} P(s | x) is the inside–outside analogue of forward–backward posteriors. It is also a derivative of log Z: adding an energy ε to pair (i, j) gives ∂ log Z / ∂ε = −P(i·j)/RT.
- **The MFE structure is the Viterbi path.** argmax_s P(s | x) = argmin_s E(s, x) is the max-product version of the same DP.
- **Sampling** (stochastic traceback, `fc.pbacktrack`) draws structures from P(s | x), like posterior path sampling in HMMs.

Every quantity below is computed with ViennaRNA 2.7.2. Before each partition function, Boltzmann factors are rescaled around the MFE, so that long sequences or large soft bonuses do not overflow.

## 2. Zero-shot ensemble scores (Foundation)

Let s* be the fixed reference structure. It is never changed per variant. Each score below is taken relative to WT and oriented so that higher = predicted fitter.

| Score | Raw quantity | Interpretation |
|---|---|---|
| S1 | −G_ens = RT log Z | overall stability (log marginal likelihood) |
| S2 | log Z_con − log Z | log P(all reference pairs form): Z_con is Z restricted to structures containing every pair of s* |
| S3 | 1 − ensemble defect | E_P[A(s)]/N: expected fraction of nucleotides in their reference state |
| S4 | −MFE | Viterbi score |
| soft(γ) | log Z_soft(γ) − log Z | defined below |

### Two clarifications

- **S2 can be −∞.** If a mutation makes a reference pair non-canonical, no structure in the model contains that pair, and P = 0. Such variants are flagged "structurally incompatible" and ranked last.
- **S3 is an expectation, not a probability.** The ensemble defect is ED = 1 − (1/N) Σ_i P(i is in its s* state), where "its s* state" means paired with its s* partner, or unpaired if s* leaves it unpaired.

### The soft functional-ensemble score unifies S3 and P(s*)

Define A(s) as the number of nucleotides whose state in s agrees with s*. Give every agreeing nucleotide an energy bonus of −γ. With ViennaRNA soft constraints this is a bonus of −γ for each position unpaired in s* when it is unpaired, and −2γ for each reference pair when it forms. Then

  Z_soft(γ) = Σ_s exp(−(E(s) − γ A(s))/RT),  so  log Z_soft − log Z = log E_P[exp(γ A(s)/RT)].

This is the **cumulant generating function** of A under the folding ensemble, evaluated at t = γ/RT. Its two limits:

- **Small γ:** log E[e^{tA}] = t E[A] + t² Var(A)/2 + …, so soft(γ) ≈ (γ/RT) · N · S3_raw. To first order, S3 is the soft score.
- **Large γ:** the structure with A = N, which is s* itself, dominates. So log E[e^{tA}] → tN + log P(s = s*). After subtracting WT, the tN term cancels, because variants have the same length N. The soft score therefore converges to the log-probability of the exact reference structure.

Both limits are verified numerically in `tests/test_physics.py`. One implementation detail: ViennaRNA stores soft-constraint energies as integers in dcal/mol, so γ must be a multiple of 0.01 kcal/mol, and the small-γ test uses a central difference at ±0.01.

Unlike S2, the soft score is always finite, so structurally incompatible variants get a graded score instead of −∞.

## 3. MechMix: which positions matter beyond the fold? (EM, latent variables)

### Generative story (one assay, positions p = 1..L)

1. Each position has a hidden mechanism label: z_p ~ Bernoulli(π). z_p = 1 means "mutating p costs function beyond what the folding ensemble predicts" (catalytic, ligand-contact, tertiary or decoding roles, plus any folding-model error).
2. Variant i carries 1 or 2 substitutions at positions M_i. Its latent fitness is
   φ_i = S_i + δ · Σ_{p ∈ M_i} z_p,  with δ ≤ 0 shared within the assay.
   S_i is the WT-relative ensemble score (the one selected on development assays by the pre-registered rule; see `results/foundation_dev_summary.md`), scaled to unit SD so that WT = 0.
3. The measured fitness, after a rank-based inverse-normal transform within the assay, is
   y_i ~ Normal(h(φ_i), σ²),  h(φ) = b0 + b1·sigmoid(k φ + c),  b1, k > 0.
   h is monotone and saturating (the "global epistasis" readout). Dead variants pile up at the floor and very active ones at the ceiling.

The log-likelihood of y alone requires summing over all 2^L configurations of z, which is a marginalization over hidden variables, as in mixture models. EM handles it.

### EM with a mean-field posterior (variational EM)

For any distribution q(z),

  log p(y | θ) ≥ ELBO(q, θ) = E_q[log p(y, z | θ)] + H(q).

The bound is tight when q equals the true posterior p(z | y, θ). We restrict q(z) = Π_p Bernoulli(q_p) (mean field).

**E-step.** Maximize the ELBO over one q_p, holding the others fixed. Setting the derivative to zero gives

  logit q_p = logit π + Σ_{i: p ∈ M_i} E_{q(z_{−p})}[ ℓ_i(z_p = 1) − ℓ_i(z_p = 0) ],

where ℓ_i(·) = log N(y_i | h(φ_i), σ²) is evaluated with the other position of variant i (if any) at its two possible values, weighted by its q. Each variant has at most 2 positions, so every expectation is an exact sum over ≤ 4 configurations.

The E-step is the BE562 "expected counts" step: q_p is the posterior responsibility of the "site" component for position p, and it pools evidence from every variant that touches p.

- **Singles only:** each variant touches one position, so the true posterior factorizes over positions. Mean field is then exact, and one update gives the exact posterior. This is checked in `tests/test_mechmix.py`.
- **With doubles:** positions are coupled. Mean field is an approximation, and coordinate updates are swept to convergence.

**M-step.** Given q:
- π = mean of q_p over observed positions. This maximizes the Bernoulli prior term, like re-estimating mixture weights from responsibilities.
- (b0, b1, k, c, δ) maximize the expected complete-data log-likelihood
  Σ_i Σ_{configs} q(config) log N(y_i | h(S_i + δ·n_site(config)), σ²),
  which is a responsibility-weighted nonlinear least-squares problem, solved with L-BFGS.
- σ² = (weighted residual sum of squares)/n, in closed form.

**Why the ELBO never decreases.** Each E-step coordinate update maximizes the ELBO over one q_p exactly. Each M-step update increases the expected complete-data log-likelihood: the L-BFGS result is accepted only if it does, and π and σ² are exact maximizers. This is coordinate ascent on one objective, so the ELBO is non-decreasing. The code asserts this at every iteration, and 10 random restarts guard against local optima.

**Switch-offs:** ensemble-only (π = 0, so z ≡ 0) and site-only (S ≡ 0). The full model must beat both, which shows that both mechanisms are needed.

## 4. Double mutants and rescue (Approach 5 inside MechMix)

The model is fit on **single mutants only**, then used to predict every double.

- **Additive baseline:** each single's measured effect is put on the latent scale with the readout learned from those same singles: β_m = h⁻¹(y_m). The prediction is ŷ_AB = h(β_A + β_B). It predicts epistasis only through the saturating h (global epistasis).
- **Additive + ensemble epistasis:** ŷ_AB = h(β_A + β_B + ΔS_AB), with ΔS_AB = S(AB) − S(A) − S(B). The measured singles carry everything that each mutation does on its own; the folding ensemble contributes only the interaction. A compensatory pair gives large positive ΔS_AB: each single breaks a pair, and the double restores it.
- **Mechanism-gated:** ΔS_AB is multiplied by (1 − q_A)(1 − q_B), the posterior probability that both positions act only through the fold. A damaged catalytic nucleotide should not be rescued by restoring pairing.
- **Measured epistasis:** ε_AB = y_AB − ŷ_AB^additive.
- **Predicted interactions are scored in each method's own terms,** using no measured data: ΔS (ensemble), ΔS4 (MFE), s_AB − s_A − s_B (Evo 2). Scoring "model minus additive" against "measured minus additive" would share the −ŷ_additive term and inflate the correlation (see `results/log.md`).
- **Rescue events:** doubles in the top 5% of ε, among doubles whose worse single is in the bottom quartile of singles. Rescue AUROC asks whether a method ranks these events above the other eligible doubles.
- **Rescue classes:** *pair-restoring* if A and B form a reference pair and the double restores canonical pairing; *distal* otherwise.

## 5. Transform of y

y is replaced by its rank-based inverse-normal transform within each assay (Blom offsets, ties averaged). Fitness scales differ wildly across assays (rates, enrichment ratios, log Kd), and the transform puts all of them on N(0, 1) quantiles. The Gaussian observation model is then a reasonable approximation, and Spearman correlations are unchanged, since they depend only on ranks.

## 6. The primary score: ensemble Bhattacharyya coefficient (`bhatt`), and `overlap`

PREREG Amendment 1 B made this the primary zero-shot score. It needs no reference structure and has no free parameters.

**Per-nucleotide state distributions.** Under the Boltzmann ensemble of section 1, nucleotide i is in exactly one of N states in any structure: paired with j (for some j ≠ i), or unpaired. Its marginal distribution over those states is

  P_x(i·j) = base-pair probability (section 1),  P_x(i unpaired) = 1 − Σ_j P_x(i·j).

That is a categorical distribution for each i: non-negative, summing to 1. It is the same per-nucleotide quantity the ensemble defect uses (section 2).

**The score.** For a variant x and the wild type w, compare the two categorical distributions at each nucleotide, then average over nucleotides:

  BC_i(x, w) = Σ_{states s} √( P_x(i in s) · P_w(i in s) ),  bhatt_raw(x) = (1/N) Σ_i BC_i(x, w).

The reported score is bhatt_raw(x) − bhatt_raw(w).

**Properties, each a one-line proof:**
- **0 ≤ BC_i ≤ 1, with equality iff the two distributions are identical.** By Cauchy–Schwarz, Σ √(p_s q_s) ≤ √(Σ p_s) √(Σ q_s) = 1, with equality iff p = q.
- **The WT scores exactly 1, so every variant scores ≤ 0 relative to the WT.** Checked on the score files: no variant in Roberts hh, Li tRNA or Peri has bhatt > 0. `overlap`, by contrast, is above WT for 0.4–2.5% of variants (next paragraph). `bhatt` measures distance from the WT ensemble. Any reshaping is penalised, in either direction, including a variant that becomes more confident in the WT's own fold. A higher score means "the ensemble is less changed", never "better than WT".
- **Relation to a standard distance.** BC = 1 − H², where H is the Hellinger distance between the two distributions. H is a monotone function of BC, so it gives identical Spearman correlations (log.md, "Not planned").
- **Relation to S3.** Replace P_w by a point mass on the reference state s*(i). Then BC_i = √P_x(i in s*(i)), and (1/N) Σ_i is "S3 with a square root inside". This is why the item-3 covariance-model reference reduced to a variant of S3 (log.md section 13.6).

**`overlap`, the version without the square root:** overlap_raw(x) = (1/N) Σ_i Σ_s P_x(i in s) P_w(i in s). This is the probability that a structure drawn from P_x and an independent structure drawn from P_w put a random nucleotide in the same state.
- Unlike BC, overlap is **not** maximised at x = w. Its WT value is Σ_s P_w(s)², the "purity" of the WT's distribution.
- A variant that concentrates on the WT's dominant state therefore scores higher than the WT itself. So overlap partly measures "confidence in the WT's favourite fold" and partly "unchanged ensemble".
- The square root removes that and makes the score a proper similarity. This is the mathematical difference behind `bhatt` beating `overlap` on dev.

**Approximation, stated.** Both scores compare per-nucleotide marginals, not whole-structure distributions. The exact structure-level coefficient, Σ_s √(P_x(s) P_w(s)) over all structures, has no closed form from base-pair probabilities. Two ensembles with identical marginals but different correlations between pairs score as identical here.

**BE562 link.** Comparing two posterior distributions computed by the inside–outside (forward–backward) algorithm. Hellinger and Bhattacharyya are the symmetric, bounded alternatives to KL divergence. Unlike KL, they stay finite when one distribution puts zero probability on a state.

## 7. Folding temperature enters through RT (`physics.rt()`)

ViennaRNA computes free energies at temperature T by rescaling every loop energy, ΔG(T) = ΔH − (T + 273.15)·ΔS, and reports the ensemble free energy G = −RT log Z. Every log-probability in section 2 is therefore −G/RT, with RT = 0.0019872 × (T + 273.15) kcal/mol.

The code originally used RT at 37 °C as a constant. That is correct only at 37 °C: at 25 °C it would mis-scale log Z (and so S2 and every soft(γ)) by the factor (25 + 273.15)/(37 + 273.15). `rt()` reads the temperature ViennaRNA is folding at. `tests/test_temperature.py` checks log Z against brute-force enumeration of every structure at 25, 37 and 42 °C.

The pre-registered model, and every held-out number, is Turner 2004 at 37 °C. Sections 13.7 and 13.9 of the log use other temperatures and parameters only as robustness checks.

## 8. Spike-and-slab mechanism model (Aim 2; replaces MechMix, PREREG Amendment 1 G)

**Why.** Section 3's MechMix gave every beyond-fold position the same penalty δ. That made it strictly less flexible than a per-mutation additive model, so it could only lose that comparison. The fix: give each position its own effect, so the additive model becomes a special case.

**Generative model (one assay; variants with 1–2 substitutions; y inverse-normal transformed, section 5):**

  z_p ~ Bernoulli(π),  β_p | z_p = 1 ~ N(0, τ²)  (the "slab"; z_p = 0 is the "spike" at 0)
  φ_i = α S_i + Σ_{p ∈ M_i} z_p β_p
  y_i ~ N(h(φ_i), σ²),  h(φ) = b0 + b1 sigmoid(φ + c),  b1 > 0

There is no slope inside the sigmoid. A slope k would be redundant with scaling α and every β together, so fixing it makes α identifiable.

**Nested special cases (same code, parameters pinned):**
- *ensemble_only*: π = 0.
- *site_only*: α = 0.
- *additive*: π = 1.
- *full*: π free.

**Variational EM.** q(z) = Π_p Bernoulli(q_p), and β, α, b, c, σ², π, τ² are point estimates. The β have a prior, so this is MAP-EM.
- **E-step**, for each position p:
  logit q_p = logit π + Σ_{i: p ∈ M_i} E_{q(z_other)}[ℓ_i(z_p=1) − ℓ_i(z_p=0)] + log N(β_p; 0, τ²).
  Here ℓ_i is the Gaussian log-likelihood of variant i. The last term appears because β_p's prior is only "paid" when the slab is on. As in section 3, at most 2 positions per variant means an exact sum over ≤ 4 configurations.
- **M-step:**
  - (b0, b1, c, α) by box-constrained L-BFGS. The box keeps h on the scale of y; unbounded, the readout absorbed α's signal (log.md section 6).
  - Each β_p minimises the responsibility-weighted squared error plus q_p β_p²/(2τ²). That is a **Gaussian prior written as an L2 penalty**, weighted by how much p is believed to be "on". It is solved by damped Gauss–Newton steps for all positions at once.
  - Closed forms: π = mean_p q_p; τ² = Σ_p q_p β_p² / Σ_p q_p; σ² = weighted residual sum of squares / n.
  - Every update maximises the ELBO in its own block, so the ELBO is non-decreasing. This is asserted in code.

**Two kinds of cross-validation, answering different questions.** Both score held-out data by per-variant log predictive density.
- *Variant-level:* other substitutions at a test variant's position stay in training, so β_p is known.
- *Position-level:* every variant at a test position is held out. β_p was never fit, so the model falls back on its prior: q_p = π, and β_p ~ N(0, τ²) **integrated out**,
  p(y | z) = ∫ N(y; h(φ_known + u), σ²) N(u; 0, k τ²) du, for k active unseen positions (Gauss–Hermite quadrature, `predict_integrated`).
  Plugging in the prior mean β_p = 0 instead (the original code) drops τ² and makes every model with position effects overconfident at unseen positions (log.md section 13.10). Either way, the only information about an unseen position is α S_i.

Position-level CV is the pre-registered primary test (full vs site_only): can the folding ensemble predict the effect of mutating a nucleotide never seen mutated?

**Variance decomposition.** Var(α S) versus Var(Σ z β), and their covariance, give the fraction of latent fitness variance carried by the fold. This is the direct quantitative form of Aim 1's "how much acts through the ensemble".

**BE562 link.** A mixture model with latent labels (EM responsibilities); a Gaussian prior as L2 regularisation (MAP); model comparison by held-out likelihood.

## 9. Covariance-model score (`cm`): the evolutionary comparator

An Rfam covariance model (CM) is a profile **stochastic context-free grammar**. It emits paired columns jointly (16 pair emissions), so it captures covariation: a compensatory double mutant that keeps Watson–Crick pairing is scored as acceptable. Infernal's `cmalign` reports a bit score

  bit(x) = log₂ P(x | CM) − log₂ P(x | null),

and we use cm(x) = bit(x) − bit(w), a log-likelihood ratio of variant against WT.

Two caveats:
- **Which score.** With its default (`--optacc`), `cmalign` reports the **inside** score: log P(x | CM) summed over all alignments, the SCFG analogue of the forward algorithm, restricted to HMM-derived bands for speed. It is not the CYK (Viterbi) score of the single best alignment. Checked on the tRNA CM with a tRNA sequence: default 45.47 bits, `--cyk` 44.13 bits. A sum over alignments must be at least the maximum, and it is.
- A CM's consensus structure is fixed. Every sequence it generates has the same pairs, which is why item 3 (log.md section 13.6) found the CM's pair distribution to be a point mass.

**Same model class, different parameters.** The folding ensemble is also an SCFG over structures (section 1). The difference is where the parameters come from: nearest-neighbour thermodynamics, versus counts from aligned homologs. That makes "does the ensemble add anything beyond the CM?" a fair question. Section 12.3 of the log reports that on held-out it does not.

## 10. Evaluation statistics

- **Signed Spearman per assay** (the RNAGym leaderboard metric): rank correlation of score with fitness. Then the mean within each RNA type, and the macro average over type means.
- **Partial Spearman given a covariate z**, used for the mutation count (co-primary metric) and for Evo 2 (complementarity):
  - rank x, y and z;
  - regress rank(x) and rank(y) on rank(z) by least squares;
  - take the Spearman correlation of the two residual vectors.

  It asks whether x predicts y beyond what z already predicts.
- **Bootstrap over assays within type** (pre-registered): resample assays with replacement inside each RNA type and recompute the macro difference; percentile 95% CI over 5,000 resamples, seed 562.
- **Family-group cluster bootstrap** (Amendment 2 H-bis): resample whole family groups instead of assays. Assays from one family (e.g. six HDV-like) are not independent, so the within-type bootstrap overstates precision. Where the two disagree, the cluster interval is the one interpreted.
- **Paired Wilcoxon signed-rank** on per-assay differences, reported beside every bootstrap. Where it disagrees with the bootstrap, the per-assay test is treated as the conservative one.
- **Moving-block bootstrap over positions** (block length 10), used only for the probing-data AUROCs in log.md section 13.3. Neighbouring nucleotides' reactivities are correlated, so resampling single positions would understate the variance.

## 11. Learned functional-ensemble energetics (Approach 3; `src/foldfit/models/energetics.py`)

**Generative model.** For a sequence x the structures follow a Boltzmann distribution with a
corrected energy,

    P_θ(s | x) = exp(−E_θ(s, x)/RT) / Z_θ(x),    E_θ(s, x) = E_Turner(s, x) + Σ_k θ_k f_k(s, x),

with seven counts f_k: unpaired A, C, G, U, and AU, CG, GU pairs. Each is added to ViennaRNA as a
soft constraint (an energy per unpaired nucleotide or per pair), so the partition function is still
ViennaRNA's dynamic programme (section 1) — we never re-implement folding. θ_k is in kcal/mol;
positive makes that element less favourable.

The functional state is the soft functional-ensemble score of section 2,

    score_{θ,γ}(x) = log Z^soft − log Z = log E_{P_θ}[ exp(γ A(s)/RT) ],

with A(s) the number of nucleotides agreeing with s*. γ is learned as well.

**Gradient: the Baum–Welch identity.** For any energy term c·g(s), d log Z/dc = −E[g]/RT
(differentiate log Σ_s exp(−(E + c g)/RT)). So

    ∂ score/∂θ_k = −(E_soft[f_k] − E[f_k]) / RT,      ∂ score/∂γ = E_soft[A] / RT.

Every expectation is linear in the base-pair probabilities, which are the posterior marginals
(forward–backward analogue): E[#unpaired b] = Σ_{i: x_i=b} P(i unpaired), E[#pairs of type t] =
Σ_{i<j of type t} P(i·j). A score is a difference of two log partition functions, so its gradient
is "expected feature counts in the functional ensemble minus in the whole ensemble" — the same
form as the EM M-step for an HMM. `tests/test_energetics.py` checks it against finite differences,
checks that θ = 0 reproduces the Foundation soft score, and checks that the unpaired soft constraint
counts every loop type (hairpin, interior, multi, exterior).

**Resolution.** ViennaRNA stores soft-constraint energies as integers in units of 0.01 kcal/mol,
so θ and γ live on a 0.01 kcal/mol grid (finite-difference tests use steps that are multiples of it).

**Observation model and MAP.** Per assay a, y is rank-inverse-normal transformed and

    y_ai ~ N( h_a(score(x_ai) − score(wt_a)), σ_a² ),   h_a(s) = b0 + b1·sigmoid(k(s − c)),  b1, k > 0.

h_a is increasing, so a higher score always means fitter; it absorbs each assay's saturation. The
readout (b0, b1, k, c, σ_a) is a nuisance: for each θ it is fitted by least squares and σ_a² = RSS/m
(profile likelihood). The profiled log-likelihood of assay a is −(m/2) log(RSS_a/m); by the
envelope theorem its gradient in θ is the partial derivative at the fitted readout,

    ∂ℓ_a/∂θ = Σ_i (m/RSS_a) (y_i − h_i) h'(s_i) · ∂s_i/∂θ.

Prior θ_k ~ N(0, 0.5²) — corrections shrink toward Turner 2004 (an L2 penalty is this Gaussian
prior); γ flat on [0.1, 3]. MAP by L-BFGS-B. Every development assay contributes the same number m
of randomly chosen variants, so each assay carries equal weight, as in the leaderboard metric.
**Uncertainty:** Laplace approximation — the inverse Hessian of −log posterior at the MAP (by central
differences of the analytic gradient) gives approximate posterior SDs.

**Only three of the seven θ are identifiable (found when freezing, PREREG Amendment 5 T).** Every
nucleotide is either paired or unpaired, and A pairs only with U, C only with G, G with C or U. So
for any structure s of a fixed sequence x:

  #unp_A = n_A − #AU,  #unp_C = n_C − #CG,  #unp_G = n_G − #CG − #GU,  #unp_U = n_U − #AU − #GU,

where n_b is the number of b's in x. Substituting into Σ_k θ_k f_k:

  Σ_k θ_k f_k = const(x) + (θ_AU − θ_A − θ_U)·#AU + (θ_CG − θ_C − θ_G)·#CG + (θ_GU − θ_G − θ_U)·#GU.

const(x) is the same for every structure, so it cancels from P_θ(s | x) = e^{−E/RT}/Z. It also cancels
from log Z^soft − log Z, because both partition functions are over structures of the same x. The
likelihood therefore depends on θ only through the three **effective pair corrections**:
AU_eff, CG_eff and GU_eff. The other four directions of θ are seen only by the prior. With a Gaussian
prior, the MAP is the minimum-norm θ that gives those three numbers, which is why the fits show
θ_A ≈ −θ_AU, θ_C ≈ −θ_CG and similar patterns. Two consequences:
(i) the interpretation ("which energy rules are wrong") is stated in AU_eff, CG_eff and GU_eff;
(ii) the Laplace Hessian is the prior precision 1/τ² along the four prior-only directions. Our
finite-difference version is degenerate there on the 0.01 kcal/mol grid, so the uncertainty quoted
is the spread of the effective corrections across the ten leave-one-family-group-out fits.
A cleaner model would use the three pair features (or per-base *paired* features in a different loop
context) directly. This would not change any score: the map from θ to the score is the same.

**Switch-off.** θ = 0 (Turner 2004) at the learned γ, and the pre-declared γ ∈ {0.5, 1, 2}.

## 12. Product of experts for the leaderboard (`scripts/combine_experts.py`, PREREG Amendment 4)

Within an assay, transform each expert score (fold `bhatt`, evolution `cm`, language model
RNA-ERNIE) and the fitness to a standard normal scale by ranks. Model each transformed expert as a
noisy measurement of a latent fitness f:

    f ~ N(0, 1),   x_k | f ~ N(a_k f, ψ_k)   independently given f.

Bayes' rule with Gaussians gives a Gaussian posterior for f whose mean is

    E[f | x] = (Σ_k a_k x_k / ψ_k) / (1 + Σ_k a_k² / ψ_k),

i.e. a precision-weighted average: each expert multiplies in a Gaussian likelihood for f — a
*product of experts*. Only the ranking matters for Spearman, so the denominator is irrelevant and
the score is Σ_k w_k x_k with w_k = a_k/ψ_k. An expert with no score for a variant contributes no
factor to the product, so it simply drops out of the sum (marginalisation of a missing
observation). Three ways to set w:

- **equal (primary):** w_k = 1, the assumption that every expert is equally reliable. No parameters
  and no fitness labels at all, so it is a zero-shot score exactly like a language model's.
- **factor analysis:** a_k and ψ_k estimated per assay by EM on the expert scores alone (the
  one-factor model above; E-step E[f|x], E[f²|x]; M-step regression of x on E[f]). Unsupervised.
- **hierarchical Bayesian regression:** y ~ N(x'w_t, σ²), w_t = w_0 + u_t, u_t ~ N(0, λ²I), w_0 ~
  N(0, I), t the RNA type; MAP is penalised least squares in closed form (Bayesian regression,
  section 10 of the course). λ chosen by leave-one-family-group-out.

On development data the equal-weight product was best, so it is the frozen primary; the learned
weights came out close to equal anyway (cm about twice the others).

## 13. Aim 2/3 statistics after Amendment 3

- **C2, predicted epistasis.** The spike-and-slab latent fitness is φ = αS + Σ z_p β_p. Position
  effects add, so for a double AB the only term that is not the sum of the two singles' terms is the
  fold's: φ_AB − φ_A − φ_B = α(S_AB − S_A − S_B). With α̂ fit on singles only, ε̂ = α̂ ΔS is the
  model's prediction of how the two mutations interact, made without seeing any double.
  Measured ε = y_AB − y_A − y_B needs no fitted readout.
- **C3.** E[z_p β_p] = q_p β_p is the posterior mean beyond-fold effect of position p; ligand
  contacts should have large |q_p β_p| because a contact can be broken without disturbing the fold.
  One-sided Mann–Whitney (equivalently AUROC > 0.5) of contact vs non-contact positions.
- **Identifiability gate.** Simulate an assay from its own fit with a known sparse z (π = 0.2 when
  the fit gives π ≈ 1), refit, and ask whether q recovers z (AUROC ≥ 0.8).

## 14. Choosing the experts out of fold (Approach 1; `scripts/leaderboard.py`, PREREG Amendment 6)

**Product of Gaussian experts.** Section 12 derived it: with x_k = a_k f + e_k, e_k ~ N(0, psi_k)
independent and f ~ N(0, 1),

  p(f | x) ∝ p(f) prod_k p(x_k | f)  ⟹  E[f | x] = (sum_k (a_k/psi_k) x_k) / (1 + sum_k a_k²/psi_k),

so ranking variants by sum_k (a_k/psi_k) x_k is ranking them by the posterior mean of fitness. The
denominator is a positive constant within an assay and does not change the ranking. An expert with
no score for a variant is a missing measurement: its factor drops out of the product, which is why
the sum runs over available experts only. Equal weights a_k/psi_k = 1 is the special case where
every expert is equally informative, and it has no free parameters.

**Fitting a_k and psi_k by EM, from the covariance alone.** The complete-data log-likelihood of
(x, f) is Gaussian, so EM is the standard factor-analysis EM. E step: with s = 1 + a' psi^-1 a,

  E[f | x] = w' x, w = psi^-1 a / s,    Var[f | x] = 1/s.

M step: regress x on the imputed factor, a <- C w / (Var[f|x] + w' C w), psi <- diag(C - a (C w)'),
where C is the sample covariance of x. **Everything in both steps depends on the data only through
C**, so EM can run on the k x k covariance instead of the n x k data — identical fixed point, a few
microseconds instead of seconds per fit, which is what makes 255 subsets x 31 assays feasible.
`tests/test_leaderboard.py` checks the covariance form against the data form of section 12 and
against the truth on simulated data.

**Why the loadings are constrained to a_k >= 0.** The likelihood is invariant under (f, a) -> (-f, -a):
the factor's sign is not identified. Each of our experts is already signed so that a higher score
means a fitter variant, so all loadings should share one sign, and we fix it as positive. Without
the constraint EM can resolve the ambiguity per expert and return a large negative weight on an
expert that is nearly uncorrelated with the rest — on `Janzen_2022_fam22` it gave lm_NT a weight of
-1.56, the weights then summed to a negative number, and the posterior mean came out as -inf/NaN.
Clipping a to the non-negative orthant in the M step is a projected EM, i.e. MAP under a prior with
positive support, and it makes an uninformative expert fall out at a_k = 0 instead. This is the
modelling assumption stated plainly: every expert measures the same latent fitness, none measures
its negation.

**Nested model selection.** The subset of experts and the weighting scheme are themselves
parameters, so they must be chosen without the data they are judged on. The folds are the 15 RNA
family groups. For each group g, score every admissible candidate by the leaderboard macro over the
other 14 groups and use the winner to predict g. The reported 31-assay macro is then assembled from
predictions that each come from a model chosen without that assay's family. This is ordinary nested
cross-validation; what makes it necessary here is that the alternative (Amendment 4) chose three
experts on 21 of the same 31 assays it then reported.

**Admissibility.** A candidate must score all assays. The covariance model has no Rfam family for
the 13 in-vitro-selected ribozyme and aptamer assays; its macro over the 18 it does cover (0.332)
exceeds every complete model, so an inner objective computed over "whatever the candidate happens
to cover" would select it and then fail on a third of the benchmark. Requiring full coverage makes
the inner comparison a comparison of models on one fixed assay set.
