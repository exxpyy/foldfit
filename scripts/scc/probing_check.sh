#!/bin/bash -l
# PREREG Amendment 9: Approach 3's independent chemical-probing check.
#   qsub -P nphfnirs scripts/scc/probing_check.sh

#$ -N probing
#$ -pe omp 16
#$ -l h_rt=8:00:00
#$ -cwd
#$ -j y
#$ -o logs/scc/$JOB_NAME.$JOB_ID.log

set -euo pipefail
module load python3/3.12.4
source .venv/bin/activate
export OMP_NUM_THREADS=1
echo "$(date) probing check, 3000 sequences"
python scripts/probing_check.py --n-seq 3000 --workers "$NSLOTS" > logs/scc/probing_check.log 2>&1
echo "$(date) done (exit $?)"
tail -n 14 logs/scc/probing_check.log
