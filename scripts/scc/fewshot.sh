#!/bin/bash -l
# PREREG Amendment 7: the few-shot adaptation setting. Runs development first, then all 31 assays.
# Submitted as a batch job so it survives the interactive session's expiry.
#
#   qsub -P nphfnirs scripts/scc/fewshot.sh

#$ -N fewshot
#$ -pe omp 16
#$ -l h_rt=8:00:00
#$ -cwd
#$ -j y
#$ -o logs/scc/$JOB_NAME.$JOB_ID.log

set -euo pipefail
module load python3/3.12.4
source .venv/bin/activate
export OMP_NUM_THREADS=1
echo "$(date) few-shot, development assays"
python scripts/fewshot.py --split dev > logs/scc/fewshot_dev.log 2>&1
echo "$(date) dev done (exit $?); few-shot, all 31 assays"
python scripts/fewshot.py --split all > logs/scc/fewshot_all.log 2>&1
echo "$(date) all done (exit $?)"
tail -n 25 logs/scc/fewshot_all.log
