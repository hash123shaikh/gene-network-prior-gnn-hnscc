# Outputs

Raw result files (CSV) of every analysis, written by the scripts in `code/steps/`. The cleaned-up versions of the
key results are in [`../tables/`](../tables/).

| Folder | Results of |
|---|---|
| `cv/` | Cross-validation of every model (`main/`) and of each sensitivity analysis (other subfolders) |
| `test/` | The held-out test set |
| `robustness/` | Summary of the sensitivity analyses |
| `null/` | 50 runs on the real network vs 50 random networks |
| `positive_control/` | Simulated signals, including larger pan-cancer cohorts |
| `graph_swap/` | Predictions after swapping the network of trained models |
| `boundary/` | The boundary-condition map |
| `interpret/`, `interpret_rev1/` | Gene importance (integrated gradients) and pathway tests |
