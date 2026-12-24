# Do gene interaction networks help graph neural networks predict cancer progression?

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8](https://img.shields.io/badge/python-3.8-blue.svg)](environment.yml)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.3-orange.svg)](https://pyg.org)
[![Release](https://img.shields.io/badge/release-v1.0.0-green.svg)](CHANGELOG.md)

A controlled evaluation of **biological gene interaction networks (STRING, Reactome) as prior knowledge for graph
neural networks (GNNs)** that predict progression-free interval (PFI) in **head and neck squamous cell carcinoma**
(TCGA-HNSC, 519 patients, 197 progression events), with randomized-network controls, positive controls, and a map of
the **boundary conditions** under which a network prior can help.

> **Short answer.** On real patients, no biological network beat a randomized network with the same number of links
> per gene, and no gene model beat clinical and pathologic variables. Simulations show *when* a network prior can help:
> only if the outcome depends jointly on linked genes, the model can find the few relevant genes, and there is enough
> data. GNNs on thousands of genes rarely met these conditions, and the trained GNNs ignored their network.

---

## Contents
- [Why this study](#why-this-study)
- [What is new](#what-is-new)
- [Study design](#study-design)
- [Results](#results)
- [When does a network prior help? (boundary conditions)](#when-does-a-network-prior-help-boundary-conditions)
- [Repository structure](#repository-structure)
- [Reproducing the analysis](#reproducing-the-analysis)
- [Pipeline map: which step produces which result](#pipeline-map-which-step-produces-which-result)
- [Data sources](#data-sources)
- [Citation](#citation) · [License](#license)

---

## Why this study

GNNs can place a tumour's gene expression on a network of known gene interactions, and reported gains are often
credited to that biological knowledge. But a GNN differs from a standard model in its architecture **and** its
network, and any network changes how information is pooled across genes. The informative test is to train the
**same model on the same data** with the biological network, with a **degree-preserving shuffled copy** (every gene
keeps its number of links but gets random partners), and with **no network**, and to check with **positive controls**
whether the method could detect a network benefit at all.

## What is new

1. **Matched controls for every model.** Every model, readout and network (GCN, GAT, SAGE-style, pooled GCN,
   network-penalised Cox, edge-product Cox; STRING and Reactome) is compared with its own degree-preserving shuffle and
   with no network, on identical splits and settings, in cross-validation and on a held-out test set.
2. **Positive controls that require the network.** Signals are planted on real expression (module means, noisy module
   copies, products of linked genes), on HNSC and on pan-cancer expression with 330–6,000 training patients, to test
   whether each method *can* use a network.
3. **Boundary conditions.** The positive controls are summarised as a map of when a network prior helps and when it
   does not (signal type × model × gene set × regularisation × sample size).
4. **Does the trained model use the network?** A graph swap after training (shuffled or no network, no retraining)
   tests whether the edges matter for the trained real-data models.
5. **Attribution check.** Gene attributions are compared across biological, shuffled and no-network models and against
   gene degree, showing that they track network structure rather than prognostic biology.

## Study design

![Study design](figures/fig1_study_design.png)

*Figure 1. (a) Data: tumour expression, clinical data and follow-up, split into a development set (5-fold ×
5-repeat cross-validation) and a held-out test set. (b) Each model is trained with the biological network, a
degree-preserving shuffle (the circled gene keeps its three links) and no network. (c) The GNN treats each patient
as a graph of genes; linked genes exchange information twice before a risk score is computed. (d) The tests and the
question each answers. (e) The boundary conditions found in the simulations.*
[PDF](figures/fig1_study_design.pdf)

## Results

### 1. No biological network beat its controls
![Real-data comparisons](figures/fig2_real_data_comparisons.png)

Primary GCN comparison, STRING minus shuffled: **+0.011 (95% CI −0.040 to 0.063)** in cross-validation, +0.037 on the
test set. Across all 17 sensitivity analyses the difference ranged from −0.012 to +0.037, none significant
([Figure S2](figures/figS2_sensitivity_analyses.png)); 50 STRING runs and 50 rewirings gave the same mean C-index
(0.589 vs 0.588, Mann–Whitney p = 0.55). Full table: [`tables/T1_network_comparisons.csv`](tables/T1_network_comparisons.csv).

### 2. The trained models barely used the network
![Edge use](figures/fig3_does_the_model_use_the_network.png)

(a) Swapping the network after training changed the test C-index of every GNN type by at most 0.014, and the patient
risk ranking stayed largely intact. (b) In a positive control where the signal lives on true edges, the same models
need the true network (gain +0.08 to +0.12 over the shuffled network).

### 3. Planted signals and random networks
![Positive controls](figures/fig4_positive_controls_and_null.png)

At the size of this cohort, planted additive signals never needed the network (a weighted sum of genes recovers
them), and planted gene-pair signals were not found by GNNs on 2,000 genes.

### 4. No gene model beat clinical and pathologic variables
![Model performance](figures/figS3_model_performance.png)

Clinical + pathologic Cox: CV C-index **0.623** (test 0.664). Full table:
[`tables/T2_model_performance.csv`](tables/T2_model_performance.csv).

### 5. Attributions follow network structure, not biology
![Attributions](figures/fig6_attributions_vs_degree.png)

With symmetric normalisation (GCN), attribution falls with a gene's number of links (ρ = −0.70) and 89 of the 100
most attributed genes have no STRING link; the direction reverses with SAGE-style aggregation.

## When does a network prior help? (boundary conditions)

![Boundary conditions](figures/fig5_boundary_conditions.png)

In the simulations, a network prior helped only when **three conditions held together**: (1) the outcome depends
jointly on linked genes, not on a weighted sum of genes; (2) the model can localise the few relevant genes, by
selecting edges (edge-product Cox) or because it is given them (GNNs on the 30 module genes); (3) there are enough
patients (≥ 1,000) and the regularisation is light. These conditions are sufficient for the generators tested, not
shown to be necessary.

| Signal | Model and genes | Training patients | Gain over shuffled (C-index) | Network helped? |
|---|---|---|---|---|
| Additive: module mean | GCN, 2,000 genes | 330 | +0.001 (-0.011 to +0.012) | No help |
| Additive: noisy module copies | GCN, 2,000 genes | 330 | -0.009 to +0.009 | No help |
| Gene-pair products, correlated genes | GCN pooled, 2,000 genes | 330 | +0.039 (+0.004 to +0.078) | Partly |
| Gene-pair products, independent genes | GNN (four types), 2,000 genes | 330 | +0.001 to +0.009 | No help |
| Gene-pair products, independent genes | Edge-product Cox, 2,000 genes | 330 | +0.040 (+0.016 to +0.112) | Helps (large effect only) |
| Gene-pair products, independent genes | Edge-product Cox, 2,000 genes | 1,000–6,000 | +0.244 to +0.281 | Helps |
| Gene-pair products, independent genes | GNN (three types), 2,000 genes, main or light reg. | 330–6,000 | -0.009 to +0.077 | No help; SAGE, light, 6,000: helps |
| Gene-pair products, independent genes | GNN (four types), 30 module genes, light reg. | 330 | +0.087 to +0.149 | Helps in one of four |
| Gene-pair products, independent genes | GNN (four types), 30 module genes, light reg. | 1,000–6,000 | +0.078 to +0.167 | Helps |
| Gene-pair products, independent genes | GNN (four types), 30 module genes, main reg. | 330–6,000 | -0.050 to +0.267 | Partly (two of 12 settings help) |
| Real data, graph swapped at prediction | Four GNN types, 2,000 genes | 415 | at most 0.014 | Edges unused |


Full tables: [`tables/T4_boundary_conditions.csv`](tables/T4_boundary_conditions.csv) and every heatmap cell in
[`tables/T5_boundary_map_cells.csv`](tables/T5_boundary_map_cells.csv).

**Practical guidance.** Test a network prior first with an explicit edge-level model or on a reduced, hypothesis-driven
gene set; check with a graph swap that a trained GNN actually uses its edges; and report degree-preserving and
positive controls with any claimed network benefit.

**Limitations.** One public cohort, one expression platform and one endpoint, without an external cohort; about 330
training patients per fold, so gains of a few hundredths in C-index cannot be excluded; GNN settings were fixed rather
than tuned (identically for every network); the boundary map is exploratory (three to eight simulations per setting).

---

## Repository structure

```
figures/         every figure of the study (PNG for viewing, PDF vector)
tables/          key results as CSV: T1 network comparisons, T2 model performance, T3 sensitivity analyses,
                 T4 boundary conditions, T5 boundary-map cells, T6 cohort characteristics
code/hgg/        Python package
  data.py          loading of expression, PFI labels and clinical/pathologic covariates
  graphs.py        STRING / Reactome networks, degree-preserving double-edge-swap shuffle
  models.py        GeneGNN (GCN, GAT, SAGE-style, pooled GCN), dense MLP, Cox partial-likelihood loss
  train.py         training with early stopping, gene selection inside training folds
  linear.py        Laplacian-penalised Cox and edge-product Cox-LASSO
  metrics.py       Harrell and Uno C-index, time-dependent AUC, integrated Brier score, corrected resampled t-test
  experiment.py    one fit of any model variant on any split
  figstyle.py      shared figure style
code/steps/      numbered pipeline steps (s01–s23) and analysis run scripts (rev*_run.sh)
scripts/         download_data.sh: fetches all public inputs and verifies their checksums
data/raw/        SHA256SUMS of every input file (data are not redistributed)
data/processed/  splits.csv: the fixed development/test split and cross-validation folds
outputs/         raw result tables (CSV) of every analysis
run_study.sh     the full pipeline, resumable from any step
```

## Reproducing the analysis

```bash
git clone https://github.com/hash123shaikh/gene-network-prior-gnn-hnscc.git
cd gene-network-prior-gnn-hnscc
conda env create -f environment.yml && conda activate genegraph
bash scripts/download_data.sh          # about 2 GB of public data, checked against data/raw/SHA256SUMS
bash run_study.sh                      # whole pipeline; bash run_study.sh 7 resumes from step 7
python code/steps/s23_export_tables.py # refresh tables/ from outputs/
```

The full pipeline takes several hours on a 24-core machine; a GPU with at least 6 GB free is used when available.
Seeds are fixed (`PYTHONHASHSEED=0`), and the development/test split and folds are read from
`data/processed/splits.csv`, so results reproduce exactly. Figures are written to `results/figures/` and LaTeX tables
to `results/tables/`.

## Pipeline map: which step produces which result

| Step | Script(s) | Produces |
|---|---|---|
| 1 | `s01_prepare_data.py` | expression and PFI labels for 519 patients |
| 2 | `s02_splits.py` | held-out test set and 5 × 5 cross-validation folds |
| 3–4 | `s03_cv.py`, `s04_summarise_cv.py` | every model in cross-validation; paired comparisons (Fig. 2, T1) |
| 5 | `s05_test.py` | held-out test set (Fig. 2, T1, T2) |
| 6–7 | `s03_cv.py` variants, `rev*_run.sh`, `s06_robustness.py` | sensitivity analyses (Fig. S2, T3) |
| 7 | `s10_null_distribution.py` | 50 seeds vs 50 rewirings (Fig. 4b) |
| 7 | `s11*_positive_control*.py`, `s14`–`s17` | positive controls on HNSC and pan-cancer expression (Figs. 3b, 4a, 5) |
| 7 | `s20_rev11_checks.py`, `s17_rev8_checks.py` | graph swap after training (Fig. 3a) |
| 8 | `s07_interpret.py`, `s12`, `s13` | integrated-gradient attributions, modules, enrichment (Fig. 6) |
| 9 | `s08`, `s09`, `s19`, `s21`, `s22` | tables, boundary map (Fig. 5, T4, T5) and all figures |
| – | `s23_export_tables.py` | the CSV tables in `tables/` |

## Data sources

All inputs are open access; exact URLs are in [`scripts/download_data.sh`](scripts/download_data.sh).

| Data | Source |
|---|---|
| TCGA-HNSC RNA-seq (HiSeqV2), clinical matrix, survival | UCSC Xena |
| TCGA Pan-Cancer Clinical Data Resource (PFI), EB++ pan-cancer expression | NCI Genomic Data Commons |
| STRING v12 human protein links (combined and detailed scores) | string-db.org |
| Reactome pathways (GMT) | reactome.org |

## Citation

If you use this code, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a
"Cite this repository" button). A manuscript describing the study is in preparation.

## License

Code released under the [MIT License](LICENSE). The input data remain under the terms of their providers.
