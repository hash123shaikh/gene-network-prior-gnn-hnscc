#!/usr/bin/env bash
# Revision 1 experiments (reviewer requests). Resumable.
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== rev1 start $(date '+%F %T')"
python code/steps/s03_cv.py --tag main --models gcn_reactomeshuffled,sage_string,sage_shuffled,sage_empty,gcn_stringexp,gcn_stringexpshuffled --n_jobs 10
python code/steps/s03_cv.py --tag connected --connected --models gcn_string,gcn_shuffled,gcn_empty --n_jobs 10
python code/steps/s11_positive_control.py
python code/steps/s10_null_distribution.py --K 50 --n_jobs 10
python code/steps/s04_summarise_cv.py --tag main
python code/steps/s04_summarise_cv.py --tag connected
echo "=== rev1 finished $(date '+%F %T')"
