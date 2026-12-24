#!/usr/bin/env bash
# Revision 2 experiments (review round 2). Resumable.
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== rev2 start $(date '+%F %T')"
python code/steps/s03_cv.py --tag connected --connected --models gcn_string,gcn_shuffled,gcn_empty --n_jobs 12
python code/steps/s03_cv.py --tag epochlog --models gcn_string,gcn_shuffled,gcn_empty,gat_string,mlp --n_jobs 12
python code/steps/s03_cv.py --tag altcfg --cfg alt --models gcn_string,gcn_shuffled,gcn_empty --n_jobs 12
(cd code/steps && python s11_positive_control.py && python s11b_positive_control_noisy.py)
for t in connected epochlog altcfg; do python code/steps/s04_summarise_cv.py --tag $t; done
echo "=== rev2 finished $(date '+%F %T')"
