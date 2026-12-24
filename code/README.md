# Code

Two parts:

## `hgg/` – the Python package
| File | What it does |
|---|---|
| `data.py` | Loads gene expression, the progression-free interval and clinical variables |
| `graphs.py` | Builds the STRING and Reactome gene networks and the shuffled copies (each gene keeps its number of links) |
| `models.py` | The graph neural networks (GCN, GAT, GraphSAGE-style, pooled GCN) and the survival (Cox) loss |
| `train.py` | Training with early stopping; gene selection inside each training fold only |
| `linear.py` | Network-penalised Cox and gene-pair (edge-product) Cox models |
| `metrics.py` | C-index, time-dependent AUC, Brier score and the statistical tests |
| `experiment.py` | One fit of any model on any data split |
| `figstyle.py` | Shared figure style |

## `steps/` – the analysis, one numbered script per step
| Scripts | Step |
|---|---|
| `s01`–`s02` | Prepare the data and the fixed train/test split |
| `s03`–`s05` | Train and test every model; compare networks |
| `s06`, `rev*_run.sh` | Sensitivity analyses |
| `s10` | 50 runs on the real network vs 50 random networks |
| `s11*`, `s14`–`s17`, `s20` | Simulated (positive-control) signals, larger cohorts, graph swap |
| `s07`, `s12`, `s13` | Gene importance (integrated gradients), modules and pathways |
| `s08`, `s09`, `s19`, `s21`, `s22` | Tables, boundary map and figures |
| `s23` | Exports the CSV tables in `tables/` |

You normally do not run these one by one: `bash run_study.sh` in the main folder runs them in order.
