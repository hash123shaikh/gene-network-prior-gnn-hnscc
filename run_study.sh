#!/usr/bin/env bash
# Full pipeline. Resumable: each step skips outputs that already exist.
# usage: bash run_study.sh [FROM_STEP]   (detached: setsid nohup bash run_study.sh 3 > outputs/logs/run.log 2>&1 &)
set -euo pipefail
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate genegraph
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=0
FROM=${1:-1}
step(){ local n=$1; shift; if [ "$n" -ge "$FROM" ]; then echo "=== step $n: $* ($(date '+%F %T'))"; "$@"; fi; }
mkdir -p outputs/logs
step 1 python code/steps/s01_prepare_data.py
step 2 python code/steps/s02_splits.py
step 3 python code/steps/s03_cv.py --tag main --n_jobs 8
step 4 python code/steps/s04_summarise_cv.py --tag main
step 5 python code/steps/s05_test.py
G=gcn_string,gcn_shuffled,gcn_empty,mlp
for ng in 1000 5000; do step 6 python code/steps/s03_cv.py --tag genes$ng --n_genes $ng --models $G --n_jobs 8; step 6 python code/steps/s04_summarise_cv.py --tag genes$ng; done
for sc in 400 900; do step 6 python code/steps/s03_cv.py --tag string$sc --score $sc --models gcn_string,gcn_shuffled --n_jobs 8; done
for sd in 1000 2000; do step 6 python code/steps/s03_cv.py --tag seed$sd --seed $sd --models $G,gat_string,gat_shuffled,gat_empty,gcn_reactome --n_jobs 8; step 6 python code/steps/s04_summarise_cv.py --tag seed$sd; done
# revision analyses (reviews 1-3): extra variants, connected genes, seeds/rewirings null, positive controls, attributions
step 7 bash code/steps/rev1_run.sh
step 7 bash code/steps/rev2_run.sh
step 7 bash code/steps/rev3_run.sh
step 7 bash code/steps/rev4_run.sh
step 7 python code/steps/s14_positive_control_scale.py
step 7 bash -c 'cd code/steps && python s15_scale_diagnostics.py'
step 7 bash code/steps/rev6_run.sh
step 7 bash -c 'cd code/steps && python s16_module_only_gnn.py'
step 7 bash code/steps/rev7_run.sh
step 7 bash code/steps/rev8_run.sh
step 7 python code/steps/s12_attribution_rev1.py
step 7 python code/steps/s06_robustness.py
step 8 python code/steps/s07_interpret.py
step 9 python code/steps/s13_module_attribution.py
step 9 python code/steps/s09_supplement_tables.py
step 9 python code/steps/s08_figures_tables.py
step 9 python code/steps/s19_boundary.py
step 9 python code/steps/s21_architecture.py
step 9 python code/steps/s22_figures.py
echo "=== finished $(date '+%F %T')"
