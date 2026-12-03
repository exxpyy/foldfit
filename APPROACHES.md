# FOLD-FIT approaches: detailed plans and implementation specifications

## The question this project answers

> **Biological question:** How do mutations alter the function of structured RNAs?
>
> **Hypothesis:** Mainly by shifting the conformational ensemble toward or away from the functional fold.
>
> **Computational goal:** Develop novel probabilistic models that predict the functional effects of mutations from folding ensembles, and use them to test the hypothesis on RNAGym.

Every approach below tests one part of this hypothesis. Mutations a model cannot explain are reported as **findings** (e.g., "these cluster at catalytic sites"), not as failures of the project.

| # | Approach | Part of the hypothesis it tests | Novel element (one line) | Role |
|---|---|---|---|---|
| **3** | Learned functional-ensemble energetics | Is the ensemble explanation limited by inaccurate energy rules, and which rules? | Folding energetics learned from mutation-function data across many RNAs | **Core** |
| **4** | EM mixture of mechanisms | How much of the mutational effect acts through the ensemble vs. functional sites? | Per-mutation posterior probability of mechanism, fit by EM | **Core** |
| **1** | Hierarchical Bayesian mixture of experts | How much does the ensemble matter relative to evolutionary constraint, in each RNA class? | Class-specific evidence weights with partial pooling | **Benchmark result** (beat Evo 2) |
| **5** | Ensemble-based rescue prediction | Does the ensemble mechanism also explain compensatory mutations? | Rescue scan through ensemble shifts, including distal rescue | Extension |
| **2** | Ensemble-gated Potts model | Do ensemble pairing probabilities explain epistasis between mutations? | Evolutionary couplings weighted by the mutant's own pairing probabilities | Extension |

**Suggested Specific Aims mapping**
- **Aim 1:** Quantify how much of mutation effects acts through the folding ensemble (Approach 4, supported by Foundation and Approach 1).
- **Aim 2:** Learn transferable functional-ensemble energetics, and determine which energy rules are wrong (Approach 3).
- **Aim 3 (if time):** Test whether the ensemble mechanism predicts compensatory mutations (Approach 5).

**Run order:** Foundation → 3 → 4 → 1 → 5 → 2. Approaches 3, 4 and 5 share one model, so later approaches reuse earlier outputs.

---

## Novelty guidelines (apply to every approach)

The rubric's top tier is *"you develop a novel computational approach,"* and the Innovation section must explain *"how your project uses and extends computational methods in a novel way."* To qualify, each approach must:

1. **Contain a new model or algorithm, not only an application.** Running ViennaRNA, Infernal or plmc on RNAGym is the Foundation, not novelty.
2. **Name the closest prior work and the exact difference.** One sentence each: "X does A; we do B, which X cannot because C."
3. **Prove that the new element matters with a nested comparison.** Every approach has a "switch-off" version that removes the novel part (e.g., γ = 0, θ = 0, a single mixture component). Report held-out log-likelihood and Spearman for both. If the novel element doesn't help, report that honestly as a finding.
4. **Pass a focused literature check before Nov 7.** Search for the specific novel element (not the general topic) on Google Scholar, bioRxiv and arXiv. Record queries and closest hits in `docs/novelty_check.md`.

Closest prior work to cite overall: EternaFold (folding parameters learned from multiple data types, including riboswitch activity); MoCHI (two- or three-state thermodynamic models fit to mutational scans, mostly proteins); protein work separating stability from function effects (incl. 2026 disentangled protein language models); Potts/EVmutation (sequence-only couplings); CODA (base pairs from epistasis, single structure); MERGE-RNA (ensembles from probing data); RNAGym/NABench (no physics or alignment-based fitness baselines).

## Probabilistic-model guidelines (apply to every approach)

The professor requires a probabilistic approach. Random forests and non-probabilistic neural networks are explicitly "bad project" examples.

1. **Write the generative story first.** Every model must be stated as "how the data are generated": distributions over structures, latent variables and observations. Put it in `docs/derivations.md` before coding.
2. **Every score is a probability quantity.** Use log-likelihood ratios (mutant vs. WT), posterior probabilities or expected values under a distribution, never unexplained heuristics.
3. **Every fit is a named inference method:** maximum likelihood, MAP (with a stated prior), EM, or Bayesian posterior inference. A squared-error loss must be presented as a Gaussian likelihood, and an L2 penalty as a Gaussian prior.
4. **No random forests, gradient-boosted trees or generic neural networks** anywhere in the pipeline. Pretrained language models (Evo 2, RNA-FM) may appear only as **precomputed likelihood ratios** (they are probability models over sequences). They are never trained, and this must be stated wherever they appear.
5. **Report uncertainty:** credible or confidence intervals on parameters (Laplace approximation, posterior samples, or bootstrap over assays), and bootstrap CIs on Spearman.
6. **Compare models probabilistically:** held-out log-likelihood and likelihood-ratio tests between nested models, in addition to Spearman.
7. **Link each method to a lecture concept in derivations:** partition function = forward algorithm (marginalizing hidden structures); pair probabilities = forward-backward posteriors; mixture = EM; structure samples = posterior sampling; combinations = Bayesian regression.

---

## Foundation (run first; existing methods, not an approach)

**Purpose:** inputs, baselines and preliminary data for the proposal. It also gives a first, partial answer to the question: how much do the default folding ensembles already explain?

```
Run the Foundation step (existing methods only).
1. Stage 0 data audit (PROJECT.md): download RNAGym fitness data, document the schema in docs/data_notes.md,
   build data/processed/assay_registry.csv, obtain reference structures and Rfam families, join published
   per-variant predictions (Evo 2, RNA-FM, all others), and verify their per-assay Spearman.
2. Split eligible structured-RNA assays into DEVELOPMENT and HELD-OUT, grouped by RNA family. Write the
   split and success criteria for every approach to results/PREREG.md BEFORE computing any of our scores.
3. Compute per-variant scores (log-likelihood ratio, mutant vs. WT):
   - physics S1–S4 via ViennaRNA (PROJECT.md definitions; fixed reference structure)
   - PSSM (pseudocounts, sequence reweighting at 0.8 identity)
   - Infernal covariance model bit-score difference (cmalign --sfile, or cmsearch --max)
   - Potts / EVmutation-style ΔE via plmc (alphabet -ACGU, theta 0.2) when effective alignment depth ≥ ~100
4. On DEVELOPMENT assays only: per-assay Spearman with bootstrap CIs and permutation p-values, by RNA
   type and single vs. multi-mutant; partial Spearman of S3 given Evo 2.
5. Save the scores to data/processed/scores/. Write results/foundation.md, ending with a plain-language
   statement of what the default folding ensembles already explain. This is the proposal's preliminary data.
```

---

## Approach 3: Learned functional-ensemble energetics ✅ CORE

**Part of the hypothesis tested:** if mutations act through the ensemble, a *better* ensemble model should explain more. Is the explanation limited by inaccurate energy rules, and which rules?

**Generative model.**
1. Structures: s ~ P_θ(s | x) = exp(−E_θ(s,x)/RT) / Z_θ(x), with E_θ = E_Turner + Σ_k θ_k f_k(s, x).
2. Functional state: the soft functional-ensemble log-probability, score_θ(x) = log Z_θ^soft(x) − log Z_θ(x), where Z^soft rewards agreement with the reference structure s* by γ per nucleotide (always finite, even when a mutation makes s* impossible).
3. Observation: y_ai ~ Normal(h_a(score_θ(x_ai)), σ_a²), monotone h_a per assay (absorbs global epistasis).
4. Prior: θ_k ~ Normal(0, τ²), so corrections shrink toward Turner.

**Inference:** MAP over θ, h_a and σ_a, with gradient-based optimization. Key identity: ∂ score/∂θ_k = E_soft[f_k] − E[f_k] (posterior minus prior expected feature counts, as in Baum-Welch), computed from ViennaRNA base-pair probabilities. Uncertainty comes from a Laplace approximation or a bootstrap over assays.

**Novel element:** folding energetics learned **from mutation-function data across many RNAs** through the functional-ensemble likelihood. EternaFold learned parameters from probing, structure and riboswitch data; MoCHI fits few-state thermodynamic models per protein. Neither learns full-ensemble RNA energetics from mutational scans with transfer to held-out families.
**Switch-off comparison:** θ = 0 (default Turner energies, i.e., Foundation S3/S2).

**What would support / refute the hypothesis:** learned θ improves held-out-family prediction *and* agreement with independent probing data → the ensemble explanation holds and was limited by energetics. No improvement → the remaining errors are not energetic: look to Approach 4.

**Pitfalls and alternatives.**
- *Overfitting with few assays:* keep K ≤ 20 interpretable features; strong prior; evaluate only on held-out families.
- *Soft constraints cannot express a desired feature:* restrict to expressible features (per-nucleotide unpaired/paired bonuses, GU terms); use a differentiable NN-model library only if Stage results justify it.
- *Slow optimization:* subsample variants per step; cache WT partition functions; limit to RNAs ≤ 200 nt first.

```
Build Approach 3 exactly as specified in its section (generative model,
MAP inference, switch-off comparison).
1. Implement features f_k (K ≤ 20) as ViennaRNA soft constraints; implement score_θ and its analytic gradient
   E_soft[f] − E[f]; verify the gradient against finite differences in tests/.
2. Fit θ, h_a, σ_a by MAP on DEVELOPMENT assays; Laplace-approximate credible intervals for θ.
3. Evaluate on HELD-OUT families: (a) zero-shot Spearman of score_θ vs. θ = 0 and Evo 2; (b) few-shot with
   h_a fit on a pre-declared 10% of each target assay; (c) held-out log-likelihood vs. θ = 0 (likelihood-ratio test).
4. Independent check: do the learned θ improve agreement with RNAGym chemical-probing data for held-out RNAs?
5. Biological readout: table of θ_k ± CI in kcal/mol, which rules move and in which direction,
   compared with known uncertainties in the literature.
Write results/approach3.md and the full derivation (generative model, MAP objective, gradient identity,
Laplace approximation) in docs/derivations.md.
```

---

## Approach 4: EM mixture of mechanisms ✅ CORE

**Part of the hypothesis tested:** *how much* of the mutational effect acts through the ensemble, and how much through functional sites (catalytic, ligand-contact, protein-binding nucleotides)?

**Generative model.** For each variant i in assay a:
1. Latent mechanism: z_i ~ Bernoulli(π_i), with π_i = σ(α_a + β·u_i). Here u_i are position features (paired in s*, distance to annotated functional sites); start with π_i = π_a.
2. If z_i = ensemble: y_i ~ Normal(h(score_ens(x_i)), σ1²), using Approach 3's learned score (or S3).
3. If z_i = site: y_i ~ Normal(g(score_evo(x_i)), σ2²), using the CM or PSSM log-likelihood ratio.

**Inference:** EM written from scratch. E-step: r_i = P(z_i = ensemble | y_i, x_i). M-step: weighted fits of monotone h and g, the variances, and π (or α, β by weighted logistic regression). The log-likelihood must never decrease; assert this.

**Novel element:** a latent-variable model giving every RNA mutation a **posterior probability of acting through the folding ensemble vs. a functional site**. Separating stability from function effects has been done for proteins (with stability predictors or disentangled language models), not for RNA folding ensembles, and not as an EM mixture.
**Switch-off comparison:** single-mechanism models (ensemble-only; evolution-only).

**What would support / refute the hypothesis:** a high fraction of harmful mutations assigned to the ensemble mechanism, with the "site" mutations enriched at annotated functional nucleotides → the hypothesis holds, with well-defined exceptions. A low ensemble fraction → mutations mostly act at functional sites, which is an equally clear answer to the question.

**Pitfalls and alternatives.**
- *Identifiability (the two components fit the same variants):* validate on simulated data with known z first; if it fails, use position features to inform π, or a hierarchical prior across assays.
- *Few functional-site annotations:* use source papers and PDB ligand contacts where available; otherwise report enrichment only for annotated assays.
- *EM local optima:* multiple random restarts; report the best likelihood and its stability across restarts.

```
Build Approach 4 exactly as specified in its section.
1. Simulation first: generate variants with known z from the fitted components; show EM recovers z (AUROC)
   and π; save the result to results/approach4_identifiability.md. Proceed only if recovery is adequate, else
   add position features to π and retest.
2. Fit per assay on DEVELOPMENT assays with ≥ 10 random restarts; assert monotone log-likelihood.
3. Compare held-out log-likelihood vs. single-mechanism models (likelihood-ratio test) on HELD-OUT assays.
4. Biological readout: per-mutation P(ensemble); per-RNA position maps; enrichment of site-mechanism
   mutations at annotated functional nucleotides (Fisher test); fraction of harmful mutations per mechanism,
   by RNA class.
Write results/approach4.md; derive the EM updates and the monotonicity argument in docs/derivations.md.
```

---

## Approach 1: Hierarchical Bayesian mixture of experts ⚠️ BENCHMARK RESULT

**Part of the hypothesis tested:** how much the folding ensemble matters **relative to** evolutionary constraint and broader sequence context, and how this differs between RNA classes (ribozymes, aptamers, tRNAs, riboswitches).

**Generative model.** For variant i in assay a (family f, class c):
y_ai ~ Normal(b_a + Σ_k w_{f,k} s_{ai,k}, σ_a²); w_{f,k} ~ Normal(μ_{c,k}, τ_k²); μ_{c,k} ~ Normal(0, 1); τ_k, σ_a ~ Half-Normal.
The experts s_k are standardized log-likelihood-ratio scores: ensemble (Approach 3 learned, else S3), PSSM, CM, Potts, Evo 2, RNA-FM.

**Inference:** full Bayesian (NUTS in NumPyro/PyMC), or MAP plus Laplace if time is short. For a held-out family, predict with the class-level weights μ_c (zero-shot).

**Novel element:** RNA-class-specific weighting of physical, evolutionary and language-model evidence, with partial pooling. A family with little data borrows strength from its class, and the *posterior weights themselves* quantify what governs mutation effects in each class. Standard ensembles use a single global weighting and include no physics.
**Switch-off comparisons:** global weights (no hierarchy); the model without the ensemble expert.

**Probabilistic caveat:** Evo 2 and RNA-FM enter only as precomputed likelihood ratios and are never trained. State this in the proposal and the presentation.

**What would support / refute the hypothesis:** a large, credible ensemble weight in structured classes, beyond the evolution and LM experts → folding carries information the other models lack. A weight near zero → evolutionary and sequence context already capture what folding explains.

**Pitfalls and alternatives.**
- *Too few families per class for pooling:* merge classes, or use a single-level model with an informative prior.
- *Expert scores strongly correlated:* report weights jointly, with their posterior correlation; interpret with ablations, not single weights.
- *Sampler problems:* non-centered parameterization; fall back to MAP + Laplace.

```
Build Approach 1 exactly as specified in its section.
1. Assemble standardized expert scores from the Foundation (and Approach 3 if available).
2. Fit the hierarchical model on DEVELOPMENT assays (NumPyro NUTS, non-centered; check R-hat and ESS).
3. HELD-OUT families: zero-shot predictions with class-level weights; Spearman vs. Evo 2 alone and vs.
   global-weight and no-ensemble-expert versions; held-out log predictive density.
4. Biological readout: posterior weight plot per RNA class with 90% credible intervals; ablations; posterior
   predictive checks.
Write results/approach1.md (state that LMs are used only as precomputed likelihoods). Derive the model,
priors and zero-shot predictive distribution in docs/derivations.md.
```

---

## Approach 5: Ensemble-based rescue prediction ✅ EXTENSION

**Part of the hypothesis tested:** if mutations act through the ensemble, then **compensatory** mutations should also act through it. Does the same mechanism explain rescue, and how often does rescue work at a distance (a second mutation destabilizing a competing misfold) rather than by restoring the broken pair?

**Model.** Uses the Approach 3 ensemble model (or default energies). Predicted epistasis in log-odds space: ε̂_AB = S(AB) − S(A) − S(B) + S(WT). Rescue score for A + B = predicted restoration of the functional-ensemble probability. Competing structures are identified by **stochastic sampling** from P_θ(s | x_A) (posterior sampling, as in the sampling lectures).

**Novel element:** predicting rescue and epistasis from shifts in the full folding ensemble, and classifying rescue as pair-restoring vs. distal (competitor-destabilizing). CODA infers pairs from epistasis but assumes a single structure and doesn't predict rescue.
**Switch-off comparisons:** the additive model (ε̂ = 0); a single-structure (MFE) version.

**Pitfalls and alternatives.**
- *Few assays with dense double mutants:* restrict to those (check coverage in the Foundation); otherwise use triple and higher-order variants via the same decomposition.
- *Distal rescue hard to verify:* report it as a prediction, with sampled structure diagrams; validate against literature where a competing fold is known.

```
Build Approach 5 exactly as specified in its section.
1. Identify assays with sufficient double-mutant coverage (Foundation registry).
2. Compute ε̂_AB; compare with measured ε_AB (Spearman, sign agreement) vs. additive and MFE-only versions,
   on HELD-OUT assays.
3. Rescue scan: for strongly harmful A, rank all 3N candidates B; evaluate precision@k and AUROC against measured doubles.
4. Classify each predicted rescue: pair restoration vs. distal (B destabilizes the dominant competitor
   structure found by fc.pbacktrack sampling of x_A). Report the fraction of measured rescues per class,
   with structure diagrams.
Write results/approach5.md; derive the epistasis decomposition and the sampling procedure in docs/derivations.md.
```

---

## Approach 2: Ensemble-gated Potts model ✅ EXTENSION

**Part of the hypothesis tested:** are interactions between mutations (epistasis) explained by base pairing **in the mutant's current folding ensemble**, or by interactions that folding cannot explain (tertiary contacts, alternative folds)?

**Generative model.** A Potts distribution over sequences, P(x) ∝ exp(Σ_i h_i(x_i) + Σ_{i<j} g(P_θ(i·j | x)) J_ij(x_i, x_j)), with gate g(p) = p^γ. Pair couplings count only to the extent the pair forms in the sequence's own ensemble. The score is the log-probability ratio, mutant vs. WT.

**Inference:** h and J by pseudo-likelihood (plmc) on the family alignment; γ by MAP on DEVELOPMENT assays.

**Novel element:** inserting each mutant's Boltzmann pairing probabilities into an evolutionary coupling model. Standard Potts couplings are fixed, whatever the mutant folds into.
**Switch-off comparison:** γ = 0 (standard Potts).

**Pitfalls and alternatives.**
- *Shallow alignments:* restrict to families with an effective depth ≥ ~100; otherwise use the CM in place of Potts.
- *Gating changes the normalization:* use it as a scoring model (log-ratio) and state that clearly; don't claim exact likelihoods.

```
Build Approach 2 exactly as specified in its section.
1. Potts h, J from the Foundation (plmc). Base-pair probabilities for mutant and WT from ViennaRNA.
2. Fit γ by MAP on DEVELOPMENT assays; compare γ = 0 (standard Potts) on HELD-OUT assays (Spearman,
   multi-mutant subset, measured epistasis ε_AB).
3. Biological readout: classify strongly epistatic pairs as (a) explained by gated pairing, or
   (b) evolutionary couplings with low pairing probability (candidate tertiary or alternative-fold interactions).
Write results/approach2.md; derive the Potts model, pseudo-likelihood and gating in docs/derivations.md.
```

---

## Checklist against the course criteria

| Criterion (Final Project slides) | How this plan meets it |
|---|---|
| Frame the question with a probabilistic model | One question, one hypothesis; every approach has an explicit generative model |
| **Develop a novel computational approach** | Each approach's novel element, proven by a switch-off comparison |
| Clear computational **and** biological purpose | Computational: predict mutation effects. Biological: how mutations alter structured-RNA function |
| Explain the algorithmic and mathematical rationale | Derivations required for every approach in docs/derivations.md |
| Feasible and well-planned, with contingency plans | The Foundation stands alone; 3 + 4 core; 1, 5, 2 independent extensions; pitfalls and alternatives per approach |
| Challenging, building on lectures | DP/forward (partition function), forward-backward (pair posteriors), ML/MAP, EM, sampling, Bayesian regression |
| Interpret results biologically | Each approach ends with a biological readout tied to the hypothesis |