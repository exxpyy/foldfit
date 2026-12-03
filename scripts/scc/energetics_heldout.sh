#!/bin/bash -l
# PREREG Amendment 5 V: score the HELD-OUT assays once with the frozen Approach 3 fit
# (configs/energetics.json, all-dev MAP), then evaluate once. Both steps refuse to overwrite an
# existing held-out output, so this job can only produce the held-out result one time.
#
#   qsub -P nphfnirs scripts/scc/energetics_heldout.sh

#$ -N en_heldout
#$ -pe omp 16
#$ -l h_rt=6:00:00
#$ -cwd
#$ -j y
#$ -o logs/scc/$JOB_NAME.$JOB_ID.log

set -euo pipefail
module load python3/3.12.4
source .venv/bin/activate
export OMP_NUM_THREADS=1
echo "$(date) frozen config sha256: $(sha256sum configs/energetics.json | cut -d' ' -f1)"
python scripts/score_energetics.py --config configs/energetics.json --split held-out --one-shot \
    --workers "$NSLOTS"
echo "$(date) scoring done; evaluating once"
python scripts/eval_energetics.py --split held-out --one-shot > logs/scc/eval_energetics_heldout.log 2>&1
echo "$(date) done -> results/energetics_held-out.csv, logs/scc/eval_energetics_heldout.log"
