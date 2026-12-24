# Gene interaction networks as prior knowledge for GNN survival prediction in HNSCC

Code and result tables for a controlled evaluation of whether biological gene interaction networks (STRING,
Reactome) help graph neural networks (GNNs) predict progression-free interval (PFI) in head and neck squamous cell
carcinoma (TCGA-HNSC, 519 patients, 197 events).

Every model is trained three times on identical splits and settings: with the biological network, with a
**degree-preserving shuffled copy** (every gene keeps its number of links, partners are random) and with **no
network**. Semi-synthetic **positive controls** plant signals on real expression to test whether the methods could
use a network at all, and the results are summarised as **boundary conditions** for a network benefit.

## Main findings

- No biological network improved the C-index over its shuffled copy or over no network, for GCN, GAT, SAGE-style
  and pooled GCNs, a Laplacian-penalised Cox model or a Cox model on products of linked genes (primary GCN
  difference +0.011, 95% CI −0.040 to 0.063; 17 sensitivity analyses, none significant).
- No gene model was better than a clinical and pathologic Cox model (C-index 0.623).
- In the simulations, a network prior helped only when the signal depended jointly on linked genes **and** the model
  could localise the relevant genes (edge-level Cox model, or GNNs given the 30 module genes) **and** there was enough
  data with light regularisation. Additive signals never needed the network.
- Swapping the network after training left the trained real-data GNNs' predictions almost unchanged.
- Integrated-gradient attributions followed gene degree (GCN ρ = −0.70) rather than prognostic biology.

## Repository layout

```
code/hgg/        package: data loading, graphs (STRING, Reactome, degree-preserving shuffle), models (GCN, GAT,
                 SAGE-style, pooled GCN, MLP), training, metrics (Harrell/Uno C, td-AUC, IBS), linear models
code/steps/      numbered pipeline steps (s01 data ... s22 figures) and the revision run scripts (rev*_run.sh)
scripts/         download_data.sh: fetches all public inputs and checks them against data/raw/SHA256SUMS
data/raw/        SHA256SUMS of every input file (data themselves are not redistributed)
data/processed/  splits.csv: the fixed development/test split and cross-validation folds
outputs/         result tables (CSV) for every analysis reported
run_study.sh     the whole pipeline, resumable from any step
```

## Reproducing the analysis

```bash
conda env create -f environment.yml && conda activate genegraph
bash scripts/download_data.sh          # about 2 GB of public data
bash run_study.sh                      # all steps; or bash run_study.sh 7 to resume from step 7
```

Steps 1–6 rebuild the main analysis, step 7 the revision analyses and positive controls, step 8 the
interpretation and step 9 the tables (`results/tables/`) and figures (`results/figures/`). The full pipeline takes
several hours on a 24-core machine; a GPU with at least 6 GB free is used when available. Seeds are fixed throughout
(`PYTHONHASHSEED=0`; splits from `data/processed/splits.csv`).

## Data sources

All inputs are open access: TCGA-HNSC expression and clinical data (UCSC Xena), the TCGA Pan-Cancer Clinical Data
Resource and EB++ expression (NCI GDC), STRING v12 human protein links, and Reactome pathways. URLs are in
`scripts/download_data.sh`.

## License

MIT (see `LICENSE`).
