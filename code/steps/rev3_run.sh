#!/usr/bin/env bash
# Revision 3 experiments (review round 3). Resumable.
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== rev3 start $(date '+%F %T')"
python code/steps/s03_cv.py --tag main --models clin_cox_path,ridge,lapcox_string,lapcox_shuffled,gcnpool_string,gcnpool_shuffled,gcnpool_empty --n_jobs 12
python code/steps/s03_cv.py --tag fixedep --cfg fixed --models gcn_string,gcn_shuffled,gcn_empty --n_jobs 12
(cd code/steps && python s11c_positive_control_interaction.py)
for t in main fixedep; do python code/steps/s04_summarise_cv.py --tag $t; done
echo "=== rev3 finished $(date '+%F %T')"
