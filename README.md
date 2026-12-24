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

## How to read the results (a two-minute primer)

- **C-index** measures how well a model ranks patients by risk. Take two patients: the C-index is the chance that
  the model gives the higher risk to the one who progresses first. **0.5 = coin toss, 1.0 = perfect.** Models
  built on tumour gene expression often reach about 0.6–0.7; most models in this study reached 0.55–0.62, and the best one 0.623.
- **Difference** = C-index with the biological network minus C-index with its control (shuffled network or no
  network). **Above 0** means the biology helped; **0** means it made no difference.
- **95% confidence interval (CI)** is the range in which the true difference probably lies. **If the interval
  includes 0, we cannot say the network helped.** A wide interval means the data cannot rule out a small effect.
- **Shuffled network**: the same genes with the same number of links each, but the partners are random. It keeps
  the *shape* of the network and removes its *biology*. If the real network does no better than this, the biology
  is not what helps.
- **Positive control**: a simulated outcome hidden inside the real expression data, where we *know* the answer.
  It tells us whether a method could find a network effect if one existed.

## Main results

### 1. Biological networks did not beat shuffled networks
![Real-data comparisons](figures/fig2_real_data_comparisons.png)

**What we did.** We trained each model three times on the same patients, splits and settings: with the STRING or
Reactome network, with a shuffled copy, and with no network. Then we compared their C-indices.

**What you see.** Each row is one comparison. The filled dot is the difference in cross-validation, with its 95%
CI as a horizontal line; the open dot is the difference on the 104 test patients who were kept aside until the end.
The grey band marks the smallest difference this study could reliably detect.

**How to interpret it.** Every interval crosses zero. For the main comparison (GCN, STRING vs shuffled) the
difference was **+0.011, 95% CI −0.040 to +0.063**: practically zero, and as likely to be a small loss as a small
gain. The test set tells the same story, and so did all 17 repeats with other settings
([Figure S2](figures/figS2_sensitivity_analyses.png)).

**What it does *not* mean.** It does not prove that gene networks are useless. With 519 patients, gains of a few
hundredths of the C-index cannot be ruled out. Results 2 and 3 explain why the models could not show a gain here.

Numbers for every comparison: [`tables/T1_network_comparisons.csv`](tables/T1_network_comparisons.csv).

### 2. The trained models hardly used their network
![Edge use](figures/fig3_does_the_model_use_the_network.png)

**What we did.** (a) We took models trained with STRING and, **without retraining**, gave them a shuffled network
or no network when they predicted the test patients. If a model relies on its network, scrambling the network
should damage its predictions. (b) As a check that this test works, we ran it in a simulation where the outcome
was built from the network.

**What you see.** (a) Each line is one trained model, scored with STRING (teal), a shuffled network (orange) and no
network (grey). The lines are almost flat: the C-index changed by **at most 0.014** for every GNN type, and the
patients' risk order stayed nearly the same. (b) In the simulation, the models given the true network clearly beat
the shuffled network (gains of about 0.08 to 0.12).

**How to interpret it.** On real patients, the GNNs learned to predict **almost entirely from the gene
expression values themselves**, not from the links between genes. So their results tell us little about whether
the network contains useful biology. Panel (b) shows that this is not a flaw of the test: when the network
matters, the test detects it.

### 3. Simulated signals and random networks
![Positive controls](figures/fig4_positive_controls_and_null.png)

**What we did.** (a) We hid known signals in the real expression data of a cohort this size. Some signals were
*additive* (an average of 30 linked genes); others came from *pairs of linked genes acting together*.
(b) We trained the GCN 50 times on STRING (with different random seeds) and 50 times on 50 different random
networks.

**What you see.** (a) Each dot is one simulation; the grey band marks gains smaller than 0.02. Almost all dots sit
inside the band. (b) The two clouds of 50 runs overlap completely, with mean C-indices of **0.589 (STRING) and
0.588 (random)**.

**How to interpret it.** (a) Additive signals need no network: simply adding up the gene values finds them. Pair
signals hidden among 2,000 genes were too hard for the GNNs at this cohort size. (b) The real network behaves
like **just one more random network**. The small differences between runs come from training randomness, not
from biology.

### 4. When can a gene network help?
![Boundary conditions](figures/fig5_boundary_conditions.png)

**What we did.** We repeated the simulations with more patients (330 to 6,000, using pan-cancer TCGA data),
with different models, and with all 2,000 genes or only the 30 relevant genes. For each setting we measured the
gain of the true network over a shuffled one.

**How to read the map.** Rows are models and gene sets; columns are the number of training patients. Each cell
shows the gain in C-index. **✓ (dark teal) = the network helped consistently**, **~ = sometimes**, **✗ = no
help**, and hatched cells were not run.

**How to interpret it.** The ✓ cells appear only where **three conditions hold together**:
1. **The outcome depends on linked genes acting together.** For additive signals the network never helped.
2. **The model can find the few relevant genes.** It helps when the model works on gene pairs directly
   (edge-product Cox, top row: up to **+0.28**), or when the model is given only the 30 relevant genes. GNNs that
   had to search among all 2,000 genes almost never benefited, even with 6,000 patients.
3. **There are enough patients and the model is not over-restrained.** Most gains appear at 1,000 patients or more
   and with light regularization.

In a typical single-cancer cohort of a few hundred patients, these conditions are rarely met, which explains
Results 1 to 3. Details: [`tables/T4_boundary_conditions.csv`](tables/T4_boundary_conditions.csv).

### 5. "Important genes" follow the network, not the biology
![Attributions](figures/fig6_attributions_vs_degree.png)

**What we did.** We asked each trained GNN which genes it relied on most, using integrated gradients, a standard
method that gives every gene an importance score. Then we compared those scores with each gene's number of links
(its *degree*) and with how strongly the gene itself is linked to progression.

**What you see.** Each dot is a gene: its importance (vertical) against its number of links (horizontal). The
black line is the typical importance at each number of links. For the GCN, importance **falls steadily as the
number of links rises** (correlation **−0.70**), and **89 of its 100 "most important" genes have no links at all**.
The GAT shows the same pattern, and the GraphSAGE-style model shows the opposite one.

**How to interpret it.** The importance ranking is mostly a side effect of **how each model mixes information
along the links**, not a discovery about cancer biology. Importance was also unrelated to how prognostic each gene
was on its own. Before presenting a GNN's gene list as biology, compare it with the list from a shuffled network.

### 6. Gene models did not beat clinical information
![Model performance](figures/figS3_model_performance.png)

**What you see.** The C-index of every model. A Cox model using only clinical and pathologic information (stage,
site, HPV, surgical margins, nodes and so on) reached **0.623**; the GCN with STRING reached 0.594. No gene-based
model was clearly better than the clinical model.

**How to interpret it.** For this endpoint in this cohort, tumour gene expression, with or without a network, did not
add clear predictive value beyond what doctors already record. Full table:
[`tables/T2_model_performance.csv`](tables/T2_model_performance.csv).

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
