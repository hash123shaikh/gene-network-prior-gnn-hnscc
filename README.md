# Do gene networks help graph neural networks predict cancer outcome?

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8](https://img.shields.io/badge/python-3.8-blue.svg)](environment.yml)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.3-orange.svg)](https://pyg.org)
[![Release](https://img.shields.io/badge/release-v1.0.1-green.svg)](CHANGELOG.md)

This repository contains the code, data splits, results, figures and tables of a study that asks one simple
question: **when a graph neural network (GNN) uses a network of known gene interactions, does that biological
knowledge actually improve the prediction of cancer progression?**

We studied 519 patients with head and neck squamous cell carcinoma from The Cancer Genome Atlas (TCGA-HNSC) and
predicted their progression-free interval from tumour gene expression.

## The answer in four sentences

1. On the real patients, the biological networks (STRING and Reactome) did **not** predict better than a shuffled
   network in which every gene keeps its number of links but gets random partners.
2. No gene-based model predicted better than a simple model of clinical and pathologic variables.
3. In simulations, a gene network helped **only when the outcome depended on linked genes acting together** and the
   model could find those few genes; with all 2,000 genes, GNNs rarely benefited.
4. The genes that the GNNs called "important" mainly reflected **how many links each gene had**, not biology.

## Why the question matters

Many papers report that GNNs on gene networks predict cancer outcome well, and credit the gain to the biology in the
network. But a GNN differs from an ordinary model in two ways at once: its architecture and its network. To know
whether the biology helped, the same model must also be trained on a **shuffled network** and on **no network**,
with everything else kept identical. That is what this study does, for every model.

## How the study works

![Study design](figures/fig1_study_design.png)

| Step | What we did | Why |
|---|---|---|
| **Data** | Gene expression, clinical data and follow-up of 519 patients; 80% for development (5 × 5 cross-validation), 20% kept aside as a test set | Honest estimate of performance |
| **Three versions of every model** | Biological network, shuffled network (same links per gene) and no network | Isolates the effect of the biology |
| **Models** | Four GNN types (GCN, GAT, GraphSAGE-style, pooled GCN) and nine standard models (Cox, LASSO, random survival forest, neural network, network-penalised Cox) | Covers the common approaches |
| **Positive controls** | Known signals planted in real expression data, with up to 6,000 patients | Tests whether the methods *could* use a network at all |
| **Checks** | Graph swapped after training; 50 runs against 50 random networks; gene importance against number of links | Tests what the trained models really rely on |

## Main results

### 1. Biological networks did not beat shuffled networks
![Real-data comparisons](figures/fig2_real_data_comparisons.png)

Every dot is one comparison (biological minus control network). All of them sit close to zero, both in
cross-validation (filled) and on the held-out test set (open). Details: [`tables/T1_network_comparisons.csv`](tables/T1_network_comparisons.csv).

### 2. The trained models hardly used their network
![Edge use](figures/fig3_does_the_model_use_the_network.png)

(a) After training, replacing the real network by a shuffled one, or removing it, barely changed the predictions.
(b) In a simulation where the signal really lives on the network, the same models do need the true network, so the
test itself works.

### 3. Simulated signals and random networks
![Positive controls](figures/fig4_positive_controls_and_null.png)

(a) For simulated signals of the size seen in real cohorts, the network gave no gain. (b) Fifty runs on the real
network and fifty runs on random networks gave the same accuracy.

### 4. When can a gene network help?
![Boundary conditions](figures/fig5_boundary_conditions.png)

Cells marked ✓ (dark teal) are settings where the network helped. This happened only when the signal came from **pairs of linked
genes**, the model **could find the few relevant genes**, and there were **enough patients**. Details:
[`tables/T4_boundary_conditions.csv`](tables/T4_boundary_conditions.csv).

### 5. "Important genes" follow the network, not the biology
![Attributions](figures/fig6_attributions_vs_degree.png)

Each dot is a gene. The importance a GNN gives to a gene depends mainly on how many links that gene has, so gene
lists from such models should be checked against shuffled networks before being called biology.

More figures (survival curves, every sensitivity analysis, performance of every model) are in [`figures/`](figures/).

## What this means in practice

If you want to use a gene network in a prediction model:

1. Compare it with a **shuffled network** and with **no network**, using the same model and settings.
2. Check, by swapping the network after training, that the model **really uses** its edges.
3. Test the idea first on a **small, hypothesis-driven set of genes** or with a model that works on gene pairs
   directly; networks over thousands of genes rarely help.

## Repository contents

| Folder | What is inside |
|---|---|
| [`figures/`](figures/) | All figures (PNG to view, PDF for print) |
| [`tables/`](tables/) | The key results as simple CSV tables |
| [`code/`](code/) | The Python package and the numbered analysis steps |
| [`data/`](data/) | Checksums of the public input data and the fixed train/test split |
| [`outputs/`](outputs/) | Raw result files of every analysis |
| [`scripts/`](scripts/) | Script that downloads all public input data |
| `run_study.sh` | Runs the whole analysis from start to end |

Each folder has its own short README.

## Run it yourself

```bash
git clone https://github.com/hash123shaikh/gene-network-prior-gnn-hnscc.git
cd gene-network-prior-gnn-hnscc
conda env create -f environment.yml && conda activate genegraph
bash scripts/download_data.sh   # downloads about 2 GB of public data and checks it
bash run_study.sh               # runs everything; "bash run_study.sh 7" restarts from step 7
```

The full run takes several hours on a 24-core computer (a GPU is used if available). Random seeds and the data split
are fixed, so the results reproduce exactly.

## Data

All data are public. TCGA-HNSC expression and clinical data come from the UCSC Xena hub and the TCGA Pan-Cancer
Clinical Data Resource; the gene networks come from STRING v12 and Reactome. The exact download links are in
[`scripts/download_data.sh`](scripts/download_data.sh).

## Limitations

One public cohort and one endpoint, without an external validation cohort; small gains (a few hundredths of the
C-index) cannot be ruled out; the simulations cover the signal types we tested, not every possible one.

## Citation and licence

A manuscript describing this study is being submitted for peer review. Until it is published, please cite this
repository with the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).
The code is released under the [MIT License](LICENSE); the input data remain under the terms of their providers.
