# Reproducing the FOLD-FIT results

Every number in the report traces to one command and one output file. This document gives the
order, the cost, and the value you should get back.

Tested on Linux, Python 3.11, 28 cores.

---

## 0. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions every reported number was produced with, most
importantly **ViennaRNA 2.7.2** and the **Turner 2004** parameters at **37 °C**. A different
ViennaRNA build will shift the folding scores slightly.

The covariance-model step additionally needs **Infernal 1.1** (`cmscan`, `cmalign`) on `PATH`.
Everything except that step runs without it.

```bash
python -m pytest tests/ -q        # 61 tests, ~10 s. Run this first.
```

## 1a. Check the reported numbers without downloading anything

```bash
python scripts/verify_paper.py      # about a minute
```

`data/verification/` holds a slim per-assay table (17 MB) with only the columns the analyses
need: fitness, mutation count, the folding score and the covariance-model score. The verifier
recomputes every headline number and compares it with the value printed in the report, with an
**independent reimplementation** of the expert combination, so agreement is evidence rather than
tautology. It prints PASS or FAIL per claim; all 12 pass.

This checks the analysis. To regenerate the folding scores from sequence, continue below.

## 1. Get the data

The benchmark is not in this repository (about 800 MB).

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Marks-lab/RNAgym", repo_type="dataset",
                  allow_patterns=["fitness_prediction/*", "README.md"],
                  local_dir="data/raw/rnagym")
PY
```

External replication additionally uses NABench (Li et al. 2025, arXiv:2511.02888); see
`scripts/external_nabench.py` for the expected layout under `data/raw/nabench/`.

**Already in the repository**, because they are small and define the analysis:

| file | what it fixes |
|---|---|
| `data/processed/assay_registry.csv` | the 31 assays, RNA types, family groups, **and the development / held-out split** |
| `data/processed/reference_structures.csv` | the reference secondary structure per assay |
| `data/processed/site_annotations_glmS.csv` | glmS ligand contacts from PDB 2Z75, used only for validation |

The split was fixed with seed 579 and written to `results/PREREG.md` before any score existed.
**Do not regenerate it** — `build_registry.py` is included for transparency, not for rerunning.

## 2. Compute the per-variant scores

This is the expensive step: 857,218 variants, each folded twice.

```bash
python scripts/compute_scores.py --split all --workers 28     # ~3-5 h on 28 cores
python scripts/cm_scores.py      --split all --cpu 28         # ~1 h, needs Infernal
```

Writes `data/processed/scores/<assay>.parquet` (31 files) and `data/processed/cm_scores/`.
Both are idempotent; rerunning skips existing files unless you pass `--overwrite`.

Everything after this point is cheap — minutes, not hours.

## 3. Reproduce each reported result

| report claim | command | output | expected |
|---|---|---|---|
| Macro, folding alone | `python scripts/leaderboard.py --split all --workers 28` | `results/leaderboard_candidates_all.csv` | **0.1875** |
| Macro, folding + covariance | same run | same file, subset `bhatt,cm` | **0.2420** |
| Count-controlled (both) | same run, column `rho_p` | same file | **0.1182 / 0.1591** |
| Ribozyme, folding alone | same run, `rna_type == Ribozyme` | same file | **0.1724** |
| Ribozyme bootstrap CI and 91.5 % | `python scripts/paper_bootstrap.py` | `results/paper_bootstrap.csv` | **[0.0705, 0.2375], 91.5 %** |
| External replication, 9 of 9 | `python scripts/external_nabench.py --workers 28` | `results/external_nabench.csv` | mean **+0.2239**, sign test **p = 0.00195** |
| glmS site recovery | `python scripts/run_spikeslab.py --split held-out --score bhatt --workers 10`<br>`python scripts/aim23_tests.py --split held-out --workers 10` | `results/aim23_held-out.json` | **p = 0.0026, AUROC 0.81**, medians **0.93 / 0.16** |
| Held-out position prediction (null) | same run | same file, key `g1_*` | **+0.030**, interval contains 0 |
| Aim 3 rescue (null) | same run, key `c2` | `results/aim23_held-out_c2.csv` | median rescue AUROC **0.568** |
| KL infinite for 99.7 % | `python scripts/divergence_choice.py` | `results/divergence_choice.csv` | **1,994 / 2,000** |
| Pipeline null | `python scripts/permutation_null.py --n-perm 2000` | `results/permutation_null.csv` | **0.0000 (sd 0.0094)**, 0 of 2,000 |
| Figures | `python scripts/paper_figures.py`<br>`python scripts/paper_figures_algo.py` | `figures/` | 7 figures (PDF) |
| **All of the above, checked at once** | `python scripts/verify_paper.py` | stdout | **12/12 PASS** |

Or run the lot after step 2:

```bash
bash reproduce_paper.sh
```

## 4. Which file is authoritative

Two leaderboard outputs exist and they are **not** interchangeable:

- **`results/leaderboard_candidates_all.csv`** — fixed-subset scores. **This is what the report
  uses**, because the report describes a fixed two-component model.
`scripts/leaderboard.py` also writes `results/leaderboard_oof_all.csv`, a hard-selection
variant whose macro is **0.1997**, and the log additionally describes an eight-expert model with
nested selection (macro **0.2444**). **Neither is used in the report.** Both are easy to pick up
by mistake; quote the fixed-subset candidates file.

## 5. What will not reproduce exactly

- **Language-model scores** are precomputed and shipped as inputs; the models are never run here.
- **Infernal covariance scores** depend on the Rfam release used.
- **Bootstraps and splits are seeded** (562 for bootstraps, 579 for the split), so they reproduce
  exactly. Per-assay few-shot splits use an MD5 digest rather than Python's `hash()`, which is
  randomised per process; the analyses shipped here do not depend on per-assay splits.
- A different **ViennaRNA** version will move folding scores in the third decimal.

## 6. The full record

`results/log.md` documents every experiment, including the negative and withdrawn ones, in the
order they were run. `results/PREREG.md` holds the 21 amendments, each committed before the
computation it governs.
