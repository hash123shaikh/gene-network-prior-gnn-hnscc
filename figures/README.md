# Figures

Every figure of the study. Each one is here twice: **PNG** to look at on GitHub, **PDF** for printing.

| File | What it shows |
|---|---|
| `fig1_study_design` | How the study works: data, the three network versions, how a GNN reads a patient, the tests, and when a network helps |
| `fig2_real_data_comparisons` | Biological network minus its control for every main comparison; all close to zero |
| `fig3_does_the_model_use_the_network` | (a) Swapping the network after training barely changes predictions. (b) In a simulation where the network matters, the models do need it |
| `fig4_positive_controls_and_null` | (a) Simulated signals at the size of a real cohort: no network gain. (b) 50 runs on the real network vs 50 on random networks: same accuracy |
| `fig5_boundary_conditions` | Map of the settings in which a network helped (✓), partly helped (~) or did not help (✗) |
| `fig6_attributions_vs_degree` | Gene "importance" from the GNNs against the number of links of each gene |
| `figS1_survival_curves` | Survival curves of high- and low-risk test patients |
| `figS2_sensitivity_analyses` | The main comparison repeated in all 17 sensitivity analyses |
| `figS3_model_performance` | Accuracy (C-index) of every model |

The figures are produced by `code/steps/s21_architecture.py` (Figure 1) and `code/steps/s22_figures.py` (all others).
