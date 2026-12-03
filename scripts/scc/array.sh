#!/bin/bash -l
# SGE array job: one task per assay, for scripts that take --assays.
#
# Submit from the project root (see docs/SCC.md):
#   qsub -P nphfnirs -t 1-$(wc -l < LIST) scripts/scc/array.sh LIST SCRIPT [extra args...]
# e.g.
#   qsub -P nphfnirs -t 1-21 scripts/scc/array.sh logs/scc/dev.txt compute_scores.py --max-higher 0 --overwrite
#
# Task i scores line i of LIST. The core count (NSLOTS, set by -pe omp) is passed on
# automatically as --workers (compute_scores.py) or --cpu (cm_scores.py).

#$ -N foldfit
#$ -pe omp 16
#$ -l h_rt=12:00:00
#$ -cwd
#$ -j y
#$ -o logs/scc/$JOB_NAME.$JOB_ID.$TASK_ID.log

set -euo pipefail
LIST=$1; SCRIPT=$2; shift 2
ASSAY=$(sed -n "${SGE_TASK_ID}p" "$LIST")
[ -n "$ASSAY" ] || { echo "no line ${SGE_TASK_ID} in $LIST"; exit 1; }

module load python3/3.12.4
source .venv/bin/activate          # also puts Infernal (.infernal/bin) on PATH
export OMP_NUM_THREADS=1           # parallelism comes from worker processes, not threads

case "$SCRIPT" in
  compute_scores.py) CORES=(--workers "$NSLOTS") ;;
  cm_scores.py)      CORES=(--cpu "$NSLOTS") ;;
  *)                 CORES=() ;;
esac

echo "$(date)  host=$(hostname)  task=${SGE_TASK_ID}  assay=$ASSAY  slots=$NSLOTS"
python "scripts/$SCRIPT" --assays "$ASSAY" "${CORES[@]}" "$@"
echo "$(date)  done"
