# FOLD-FIT

**Predicting RNA mutation effects from thermodynamic ensembles, and inferring beyond-fold
functional mechanisms.**

Ege Topkoc and Arush Vyas — BE562 Computational Biology, Boston University.

Structured RNAs work by folding. This project asks whether a mutation's effect on function can be
predicted from how much it shifts the RNA's **Boltzmann folding ensemble**, using no fitness data
and nothing trained — and, where folding cannot explain an effect, whether the residual localises
to nucleotides with a direct chemical role.

## What is here

A **zero-shot score.** Each nucleotide gets a categorical distribution over its possible pairing
partners and the unpaired state, obtained from base-pair marginals under the Turner 2004 model
(McCaskill's algorithm, via ViennaRNA). A variant is scored by the Bhattacharyya overlap between
its distributions and the wild type's, averaged over positions. **No parameter is fitted to
fitness data.**

A **mechanism model.** A spike-and-slab latent-variable model in which each position carries a
Bernoulli indicator for acting beyond what folding explains, and its own Gaussian effect size,
fitted by mean-field variational EM.

## Headline results

| result | value |
|---|---|
| Ribozyme Spearman, folding alone | **0.1724** — above all 12 published models on this category |
| Ribozyme Spearman, folding + covariance model | **0.2323** |
| Evo 2 (40B), published ribozyme baseline | 0.1081 |
| Macro across three RNA types | 0.1875 (folding) / 0.2420 (+ covariance) vs Evo 2's 0.2120 |
| Count-controlled macro | 0.1182 / 0.1591 |
| External replication, nine libraries of one unseen study | **9 of 9**, sign test *p* = 0.002 |
| glmS ligand-contact recovery, held out, no annotation in the fit | **AUROC 0.81**, *p* = 0.0026 |

Honest framing, kept throughout: the **overall** difference against Evo 2 is *not* statistically
resolved; the ribozyme comparison is one-sample against a fixed published value rather than
paired; and held-out *position prediction* was a null even though site *recovery* succeeded.

## Reproducing

**[REPRODUCE.md](REPRODUCE.md)** maps every reported number to a command and an output file, with
expected values and runtimes.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -q                 # 75 tests
# download the benchmark (REPRODUCE.md step 1), then:
bash reproduce_paper.sh --scores           # scores are the slow part, a few hours
```

## Layout

```
src/foldfit/          physics.py (scores), models/spikeslab.py (mechanism model),
                      evaluate.py, structures.py, evo.py
scripts/              one entry point per experiment; see REPRODUCE.md for the ones
                      that produce reported numbers
tests/                75 tests, including a brute-force check of the partition-function
                      recursion and a cross-process check of split reproducibility
results/              log.md (every experiment, negative ones included),
                      PREREG.md (21 amendments, each committed before its computation),
                      RESULTS_TABLE.md, and the result files themselves
docs/                 derivations.md (the mathematics), data_notes.md
data/processed/       the assay registry, reference structures and glmS annotations are
                      tracked; everything large is regenerated
```

## How the work was run

Development and held-out assays were split by **RNA family group** before any score was computed,
so related molecules never straddle the split. Success criteria were pre-registered in
`results/PREREG.md` before the computations they govern. Held-out evaluation was run once.
Negative, inconclusive and withdrawn results are recorded in `results/log.md` at the same level of
detail as the successes.
