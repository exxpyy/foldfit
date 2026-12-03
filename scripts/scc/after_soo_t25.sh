#!/bin/bash
# 2026-11-30: queued on the interactive node (scc-b24, 32 cores) behind the T25 Soo re-fold.
# Andronescu 2007 at 37 C on the 21 dev assays (planned cluster work item 2). Development only.
set -uo pipefail
cd ~/final_project
source .venv/bin/activate
export OMP_NUM_THREADS=1
while pgrep -u "$USER" -f "compute_scores.py --assays Soo_2021_ribozyme" >/dev/null; do sleep 30; done
echo "$(date) Andronescu 2007, dev"
python scripts/compute_scores.py --split dev --max-higher 0 --workers 31 --params andronescu2007
echo "$(date) andronescu exit=$?"
