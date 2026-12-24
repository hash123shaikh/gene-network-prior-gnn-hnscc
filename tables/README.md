# Tables

The key results as plain CSV files, readable in Excel or any spreadsheet program.

The accuracy measure is the **C-index**: 0.5 means guessing and 1.0 means perfect ranking of patients by risk.
A "difference" is the C-index with the biological network minus the C-index with its control.

| File | What it contains |
|---|---|
| `T1_network_comparisons.csv` | Biological vs shuffled and vs no network, for every model: difference, 95% confidence interval, in cross-validation and on the test set |
| `T2_model_performance.csv` | Accuracy of every model in cross-validation and on the test set |
| `T3_sensitivity_analyses.csv` | The main comparison repeated with other gene numbers, network thresholds and training settings |
| `T4_boundary_conditions.csv` | When a network helped in the simulations, and why |
| `T5_boundary_map_cells.csv` | Every cell of the boundary map in Figure 5 |
| `T6_cohort.csv` | Patient characteristics of the development and test sets |

These tables are written by `code/steps/s23_export_tables.py` from the raw results in `outputs/`.
