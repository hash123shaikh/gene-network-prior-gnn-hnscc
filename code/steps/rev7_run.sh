#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== rev7 start $(date '+%F %T')"
python code/steps/s03_cv.py --tag lightcfg --cfg light --models gcn_string,gcn_shuffled,gcn_empty,sage_string,sage_shuffled,sage_empty,gcnpool_string,gcnpool_shuffled,gcnpool_empty --n_jobs 12
python code/steps/s04_summarise_cv.py --tag lightcfg
echo "=== rev7 finished $(date '+%F %T')"
