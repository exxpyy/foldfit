#!/bin/bash -l
# PREREG Amendment 8: the out-of-scope negative control, all eligible assays (<= 425 nt).
#   qsub -P nphfnirs scripts/scc/out_of_scope.sh

#$ -N oos_ctrl
#$ -pe omp 16
#$ -l h_rt=8:00:00
#$ -cwd
#$ -j y
#$ -o logs/scc/$JOB_NAME.$JOB_ID.log

set -euo pipefail
module load python3/3.12.4
source .venv/bin/activate
export OMP_NUM_THREADS=1
echo "$(date) out-of-scope control, constructs <= 425 nt"
python scripts/out_of_scope_control.py --workers "$NSLOTS" > logs/scc/out_of_scope.log 2>&1
echo "$(date) done (exit $?)"
tail -n 30 logs/scc/out_of_scope.log
