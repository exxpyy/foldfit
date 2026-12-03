#!/bin/bash -l
# Approach 3, leave-one-family-group-out on DEVELOPMENT assays: task i trains theta with family
# group i left out, then scores that group's assays with it. Gives an honest dev estimate of the
# learned energetics (the all-dev fit, configs/energetics.json, is in-sample on dev).
#
#   python -c "import pandas as pd; r=pd.read_csv('data/processed/assay_registry.csv'); print('\n'.join(sorted(r[r.split=='dev'].family_group.unique())))" > logs/scc/dev_groups.txt
#   qsub -P nphfnirs -t 1-$(wc -l < logs/scc/dev_groups.txt) scripts/scc/energetics_logo.sh logs/scc/dev_groups.txt

#$ -N en_logo
#$ -pe omp 16
#$ -l h_rt=8:00:00
#$ -cwd
#$ -j y
#$ -o logs/scc/$JOB_NAME.$JOB_ID.$TASK_ID.log

set -euo pipefail
LIST=$1
GROUP=$(sed -n "${SGE_TASK_ID}p" "$LIST")
[ -n "$GROUP" ] || { echo "no line ${SGE_TASK_ID} in $LIST"; exit 1; }
SAFE=$(printf '%s' "$GROUP" | tr -c 'A-Za-z0-9' '_')
module load python3/3.12.4
source .venv/bin/activate
export OMP_NUM_THREADS=1
echo "$(date) group: $GROUP -> configs/energetics_logo/$SAFE.json on $NSLOTS cores"
python scripts/run_energetics.py --workers "$NSLOTS" --m 300 --maxiter 40 \
    --leave-out-group "$GROUP" --out "configs/energetics_logo/$SAFE.json"
mapfile -t ASSAYS < <(python -c "
import pandas as pd, sys
r = pd.read_csv('data/processed/assay_registry.csv')
print('\n'.join(r[(r.split == 'dev') & (r.family_group == sys.argv[1])].assay_id))" "$GROUP")
python scripts/score_energetics.py --config "configs/energetics_logo/$SAFE.json" \
    --assays "${ASSAYS[@]}" --workers "$NSLOTS"
echo "$(date) done"
