#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== rev6 start $(date '+%F %T')"
python code/steps/s03_cv.py --tag main --models eplasso_string,eplasso_shuffled --n_jobs 12
(cd code/steps && python s11f_edgeprod_hnsc_control.py)
python code/steps/s04_summarise_cv.py --tag main
python code/steps/s05_test.py
echo "=== rev6 finished $(date '+%F %T')"
