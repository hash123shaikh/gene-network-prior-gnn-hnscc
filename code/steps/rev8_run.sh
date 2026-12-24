#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== rev8 start $(date '+%F %T')"
python code/steps/s03_cv.py --tag main --models lapcox_string,lapcox_shuffled,ridge --n_jobs 12
python code/steps/s04_summarise_cv.py --tag main
(cd code/steps && OMP_NUM_THREADS=8 python s17_rev8_checks.py)
python code/steps/s05_test.py
echo "=== rev8 finished $(date '+%F %T')"
