# FOLD-FIT

**Learning functional RNA conformational ensembles to predict the effects of mutations.**

FOLD-FIT asks how mutations break structured RNAs such as ribozymes, tRNAs and aptamers: by shifting
the RNA's folding ensemble away from its functional fold, or by damaging nucleotides with direct
catalytic, binding or tertiary roles. Using deep mutational scanning data from the RNAGym benchmark,
we (1) score variants zero-shot with exact Boltzmann folding ensembles (McCaskill's algorithm in
ViennaRNA), measuring agreement with each RNA's functional fold, and compare against Evo 2 and
EVmutation; (2) fit a latent-variable mixture model with expectation-maximization to find nucleotides
whose effects the folding ensemble cannot explain; and (3) test whether ensemble interactions predict
compensatory rescue in double mutants. Methods are developed on one set of RNA families and evaluated
once on held-out families.

Every model here is probabilistic: each score is a log-likelihood ratio, posterior probability or
expectation, and each fit is maximum likelihood, MAP under a stated prior, EM, or a Bayesian
posterior. RNA language models enter only as precomputed likelihood ratios and are never trained.

## Where it stands

**[`STATUS.md`](STATUS.md) is the full report** — methods, every number with its confidence interval,
the negative results, and the limits. Summary:

A hierarchical Bayesian product of experts, selected and fitted out of fold over RNA family groups,
places **2nd of 30 entries** on the benchmark's current ncRNA leaderboard and **1st among models that
score every variant**:

| rank | model | macro |
|---|---|---|
| 1 | EVmutation\* | 0.3034 |
| **2** | **this work** | **0.2331** [0.1657, 0.2979] |
| 3 | RNA-2Di | 0.2165 |
| 4 | AIDO.RNA (650M) | 0.2109 |
| 5 | Evo 2 (40B) | 0.2053 |

\* scored on the 59.5% of variants its alignments cover.

Two stronger results sit underneath that ranking:

- **On ribozymes, at every mutation count from 1 to 9, we rank mutations better than every pretrained
  RNA language model**, Evo 2 40B included. This is the comparison that removes the confound of
  "more mutations are worse", and it holds at nine independent counts rather than resting on one
  aggregate. EVmutation turns negative past four mutations; we do not.
- **Few-shot adaptation on a pre-declared 10% of an assay adds +0.1404 [+0.0923, +0.2294]**, with the
  right sign on **all 31 of 31 assays**. Spearman is invariant to monotone transformations, so the
  gain cannot come from a fitted readout — only from reweighting the experts.

**The honest caveat, stated up front:** the macro ranking is a point estimate. Our interval contains
the three models just below us, so at 95% the macro does not separate us from them, and no paired
test is possible because only category-level aggregates are published. The one aggregate comparison
that *does* resolve is ribozymes under the original protocol: 0.2452 [0.1423, 0.3156] against 0.1081,
with 99.3% of cluster-bootstrap resamples above the comparator.

Results that did not work are reported at the same level of detail in `STATUS.md`: the learned
energetics fail their held-out test, the out-of-scope control fails as registered before a
mutation-count confound explains it, there is no useful RNA-type-specific weighting, and the five
assays the model fails are all in-vitro-selected RNAs with no natural homologs, where folding
thermodynamics is actively misleading.

## Layout

```
src/foldfit/     ensemble scores, evolutionary scores, the approach models, evaluation
scripts/         one entry point per experiment; see each file's docstring
tests/           48 correctness tests
docs/            derivations.md (plain-math derivation of every method), data_notes.md
results/         result tables; STATUS.md reports what they mean
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/hier_leaderboard.py --split all     # the combined model, out of fold
python scripts/aggregate_v02.py                    # both leaderboard protocols + within-count
python scripts/fewshot.py --split all              # few-shot adaptation
python scripts/permutation_null.py --n-perm 2000   # the pipeline null
python -m pytest tests/ -q                         # 48 tests
```

`python scripts/app.py` serves an interactive page on `127.0.0.1:8787`: click a nucleotide and the
base-pair probability matrix, the pairing arcs and every wild-type-relative score update, with real
ViennaRNA folding on demand and measured fitness shown where that variant was assayed.

(Ege Topkoc and Arush Vyas).
