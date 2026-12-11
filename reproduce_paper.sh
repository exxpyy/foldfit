#!/usr/bin/env bash
# Reproduce every number reported in the FOLD-FIT paper.
#
#   bash reproduce_paper.sh            # analysis only; assumes step 2 of REPRODUCE.md is done
#   bash reproduce_paper.sh --scores   # also recompute per-variant scores (hours)
#
# Stops at the first failure. See REPRODUCE.md for expected values.
set -euo pipefail

W=${WORKERS:-$(nproc)}
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

[ -d .venv ] && source .venv/bin/activate

say "Tests (do not proceed if these fail)"
python -m pytest tests/ -q

if [ "${1:-}" = "--scores" ]; then
  say "Per-variant physics scores  (hours)"
  python scripts/compute_scores.py --split all --workers "$W"
  say "Covariance-model scores  (needs Infernal)"
  python scripts/cm_scores.py --split all --cpu "$W"
fi

if [ ! -d data/processed/scores ] || [ -z "$(ls -A data/processed/scores 2>/dev/null)" ]; then
  echo "ERROR: data/processed/scores is empty. Run with --scores, or see REPRODUCE.md step 2." >&2
  exit 1
fi

say "Benchmark macro, per type, and count-controlled"
python scripts/leaderboard.py --split all --workers "$W"

say "Ribozyme bootstrap against the published Evo 2 value"
python scripts/paper_bootstrap.py

say "External replication (NABench)"
python scripts/external_nabench.py --workers "$W" || \
  echo "  skipped: NABench data not present (see REPRODUCE.md step 1)"

say "Mechanism model: glmS site recovery, held-out position test, rescue"
python scripts/run_spikeslab.py --split held-out --score bhatt --workers "$W"
python scripts/aim23_tests.py --split held-out --workers "$W"

say "Why Bhattacharyya and not KL"
python scripts/divergence_choice.py

say "Pipeline null (2000 label shuffles)"
python scripts/permutation_null.py --n-perm 2000

say "Figures"
python scripts/paper_figures.py
python scripts/paper_figures_algo.py

say "Done. Compare against the table in REPRODUCE.md section 3."
