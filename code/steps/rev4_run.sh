#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh; conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== rev4 start $(date '+%F %T')"
(cd code/steps && python s11d_positive_control_decorrelated.py && python s11e_laplacian_smooth_controls.py)
echo "=== rev4 finished $(date '+%F %T')"
