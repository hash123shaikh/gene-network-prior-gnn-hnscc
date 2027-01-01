# Do gene networks help graph neural networks predict cancer outcome?

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8](https://img.shields.io/badge/python-3.8-blue.svg)](environment.yml)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.3-orange.svg)](https://pyg.org)
[![Release](https://img.shields.io/badge/release-v1.1.0-green.svg)](CHANGELOG.md)
[![Website](https://img.shields.io/badge/website-try%20it-007d7d.svg)](https://hash123shaikh.github.io/gene-network-prior-gnn-hnscc/)

**[Try it in your browser](https://hash123shaikh.github.io/gene-network-prior-gnn-hnscc/):** choose a gene, swap its real network for a shuffled one, and see what happens to the prediction.

This repository contains the code, data splits, results, figures and tables of a study that asks one simple
question: **when a graph neural network (GNN) uses a network of known gene interactions, does that biological
knowledge actually improve the prediction of cancer progression?**

We studied 519 patients with head and neck squamous cell carcinoma from The Cancer Genome Atlas (TCGA-HNSC) and
predicted their progression-free interval from tumour gene expression.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/opening-dark.svg">
  <img src="docs/images/opening-light.svg" width="100%" alt="Six steps. 1, the cancer starts in the mouth (314 patients), the voice box (116), the throat (79) or other sites (10). 2, cells of the squamous lining become a tumour. 3, sequencing the RNA shows which genes are active. 4, genes work in networks, here around KRT14. 5, a graph neural network ranks patients from lower to higher risk. 6, its C-index is 0.594 with the real network, 0.582 with a shuffled one and 0.589 with none: no clear difference.">
</picture>

<sub>Drawings: [Servier Medical Art](https://smart.servier.com) (CC BY 3.0), DBCLS (CC BY 4.0) and Marcel Tisch (CC0), via
[Bioicons](https://bioicons.com). [Details and changes](docs/images/drawings/).</sub>

**On this page:**
[The answer](#the-answer-in-four-sentences) ·
[Why it matters](#why-the-question-matters) ·
[How it works](#how-the-study-works) ·
[Reading the results](#how-to-read-the-results-a-two-minute-primer) ·
[Main results](#main-results) ·
[In practice](#what-this-means-in-practice) ·
[Run it](#run-it-yourself) ·
[Data](#data) ·
[Limitations](#limitations) ·
[Citation](#citation-and-licence)

## The answer in four sentences

1. On the real patients, the biological networks (STRING and Reactome) did **not** predict better than a shuffled
   network in which every gene keeps its number of links but gets random partners.
2. No gene-based model predicted better than a simple model of clinical and pathologic variables.
3. In simulations, a gene network helped **only when the outcome depended on linked genes acting together** and the
   model could find those few genes; with all 2,000 genes, GNNs rarely benefited.
4. The genes that the GNNs called "important" mainly reflected **how many links each gene had**, not biology.

> [!IMPORTANT]
> This is a **negative result, and it is reported as one**. It does not say that gene networks are useless. It says that
> a good score from a GNN is not proof that the biology in its network did the work.

## Why the question matters

Many papers report that GNNs on gene networks predict cancer outcome well, and credit the gain to the biology in the
network. But a GNN differs from an ordinary model in two ways at once: its architecture and its network. To know
whether the biology helped, the same model must also be trained on a **shuffled network** and on **no network**,
with everything else kept identical. That is what this study does, for every model.

### One gene, two networks

Take **KRT14**. It is a keratin, a building block of squamous cells, the cells from which this cancer grows.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/one-gene-dark.svg">
  <img src="docs/images/one-gene-light.svg" width="100%" alt="The gene KRT14 with 12 links in two networks. Left, STRING: other keratins, involucrin, loricrin, filaggrin and desmoglein 1. Right, shuffled: unrelated genes such as gastrin and a brain receptor.">
</picture>

On the left are its 12 partners in STRING: mostly other keratins and proteins of the skin barrier. A biologist would nod.
On the right, KRT14 still has 12 links, but its partners were drawn at random. They now include gastrin (`GAST`), a
hormone of the stomach, and `GABRB3`, a receptor of the brain. The biology is gone; only the shape is left.

**So here is the test.** If a GNN learns from the biology, it should predict better with the left network than with the
right one. Would it?

> [!NOTE]
> The picture shows one shuffled copy. [See the same swap for any of the 2,000 genes](https://hash123shaikh.github.io/gene-network-prior-gnn-hnscc/?gene=KRT14). The study used many, including 50 different ones in
> [result 3](#3-simulated-signals-and-random-networks).

## How the study works

![Study design](figures/fig1_study_design.png)

| Step | What we did | Why |
|---|---|---|
| **Data** | Gene expression, clinical data and follow-up of 519 patients; 80% for development (5 × 5 cross-validation), 20% kept aside as a test set | Honest estimate of performance |
| **Three versions of every model** | Biological network, shuffled network (same links per gene) and no network | Isolates the effect of the biology |
| **Models** | Four GNN types (GCN, GAT, GraphSAGE-style, pooled GCN) and nine standard models (Cox, LASSO, random survival forest, neural network, network-penalised Cox) | Covers the common approaches |
| **Positive controls** | Known signals planted in real expression data (in some tests the 30 signal genes get simulated values), with up to 6,000 patients | Tests whether the methods *could* use a network at all |
| **Checks** | Graph swapped after training; 50 runs against 50 random networks; gene importance against number of links | Tests what the trained models really rely on |

### From samples to patients

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/patient-flow-dark.svg">
  <img src="docs/images/patient-flow-light.svg" width="100%" alt="Patient flow. 566 samples, minus 44 normal tissue and 2 metastases, gives 520 primary tumours; minus 1 without a follow-up time gives 519 patients, 197 of whom progressed. 415 patients (158 progressed) for development and 104 (39 progressed) for the test. Cross-validation with 5 parts, repeated 5 times, gives 25 scores per model.">
</picture>

Every model saw exactly the same patients in the same 25 rounds. So when two versions of a model differ, the patients
are not the reason.

> [!TIP]
> The split is stored in [`data/processed/splits.csv`](data/processed/splits.csv). Use it to compare your own model with
> ours on the same patients.

### The whole project in one picture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/workflow-dark.svg">
  <img src="docs/images/workflow-light.svg" width="100%" alt="The study workflow. a, public data: TCGA-HNSC, STRING, Reactome and TCGA Pan-Cancer. b, every graph model is trained with the biological network, a shuffled network and no network. c, seven questions with the gain of the real over the shuffled network: near zero on real patients and in simulations with all 2,000 genes, with one exception; mostly 0.08 to 0.27 when the model gets only the 30 right genes; 0.28 for a model that reads gene pairs.">
</picture>

Read part **c** from top to bottom, like a detective story. On real patients the network adds almost nothing (1). It
was not bad luck (2), and the trained models hardly look at their network (3). Is the method blind, then? We planted
signals that *do* follow the network. GNNs still missed them among 2,000 genes (4), and with 6,000 patients only one
setting found them (5). But once a model gets the right genes (6), or reads linked pairs directly (7), the gain appears.

**The network can help. The hard part is finding the few genes that matter.**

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
- **Positive control**: a simulated outcome hidden inside the expression data, where we *know* the answer. All
  genes keep their measured values, except that in some tests the 30 signal genes get simulated ones.
  It tells us whether a method could find a network effect if one existed.

> [!TIP]
> Short on time? Read only the lines that start with **How to interpret it** below.

## Main results

### 1. Biological networks did not beat shuffled networks
![Real-data comparisons](figures/fig2_real_data_comparisons.png)

**What we did.** We trained each model three times on the same patients, splits and settings: with the STRING or
Reactome network, with a shuffled copy, and with no network. Then we compared their C-indices.

**What you see.** Each row is one comparison. The filled dot is the difference in cross-validation, with its 95%
CI as a horizontal line; the open dot is the difference on the 104 test patients, who were never used for training.
The grey band marks the smallest difference this study could reliably detect.

**How to interpret it.** Every interval crosses zero. For the main comparison (GCN, STRING vs shuffled) the
difference was **+0.011, 95% CI −0.040 to +0.063**: close to zero, and the interval reaches from a small loss to a small
gain. The test set tells the same story, and so did all 17 repeats with other settings
([Figure S2](figures/figS2_sensitivity_analyses.png)).

> [!WARNING]
> **What it does *not* mean.** It does not prove that gene networks are useless. With 519 patients, gains of a few
> hundredths of the C-index cannot be ruled out: for the main comparison, only a difference of about **0.07** or more
> would have been found reliably (80% power). Results 2 and 3 explain why the models could not show a gain here.

Numbers for every comparison: [`tables/T1_network_comparisons.csv`](tables/T1_network_comparisons.csv).

### 2. The trained models hardly used their network
![Edge use](figures/fig3_does_the_model_use_the_network.png)

**What we did.** (a) We took models trained with STRING and, **without retraining**, gave them a shuffled network
or no network when they predicted the test patients. If a model relies on its network, scrambling the network
should damage its predictions. (b) As a check that this test works, we ran it in a simulation where the outcome
was built from the network.

**What you see.** (a) Each line is one trained model, scored with STRING (teal), a shuffled network (orange) and no
network (grey). The lines are almost flat: **on average, the C-index changed by at most 0.014** for every GNN type
(up to 0.046 for a single model), and the patients' risk order stayed similar. (b) In the simulation, the models given the true network clearly beat
the shuffled network (gains of about 0.08 to 0.12).

**How to interpret it.** On real patients, the GNNs learned to predict **almost entirely from the gene
expression values themselves**, not from the links between genes. So their results tell us little about whether
the network contains useful biology. Panel (b) shows that this is not a flaw of the test: when the network
matters, the test detects it.

> [!TIP]
> **Try this on your own GNN.** It needs no retraining: predict once with your network, once with a shuffled copy, and
> compare. If the scores agree, the network did not make the prediction.

### 3. Simulated signals and random networks
![Positive controls](figures/fig4_positive_controls_and_null.png)

**What we did.** (a) We hid known signals in the real expression data of a cohort this size. Some signals were
*additive* (an average of 30 linked genes); others came from *pairs of linked genes acting together*.
The 30 signal genes kept their measured values in the plain additive tests. They were replaced by noisy copies of their
average in the "noisy" tests, and by independent random numbers in the pair tests.
(b) We trained the GCN 50 times on STRING (with different random seeds) and 50 times on 50 different random
networks.

**What you see.** (a) Each dot is one simulation; the grey band marks gains smaller than 0.02. Single simulations
scatter on both sides of zero, but every average (short bar) lies inside the band. (b) The two clouds of 50 runs overlap completely, with mean C-indices of **0.589 (STRING) and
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

> [!TIP]
> [Move the slider yourself](https://hash123shaikh.github.io/gene-network-prior-gnn-hnscc/#when): more patients, fewer genes, another signal, and see when the network starts to help.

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
was on its own.

> [!CAUTION]
> Before presenting a GNN's gene list as biology, compare it with the list from a shuffled network. A convincing list of
> genes can come from the wiring alone.

### 6. Gene models did not beat clinical information
![Model performance](figures/figS3_model_performance.png)

**What you see.** The C-index of every model. A Cox model using only clinical and pathologic information (stage,
site, HPV, surgical margins, nodes and so on) reached **0.623**; the GCN with STRING reached 0.594. No gene-based
model was clearly better than the clinical model.

**How to interpret it.** For this endpoint in this cohort, tumour gene expression, with or without a network, did not
predict better than what doctors already record. Whether genes add something *on top of* all clinical and pathologic
information was not tested. Full table:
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
| [`scripts/`](scripts/) | Scripts that download all public input data and collect the results for the website |
| [`web/`](web/) | The [website](https://hash123shaikh.github.io/gene-network-prior-gnn-hnscc/) |
| [`tests/`](tests/) | Checks that the website shows the published numbers |
| [`docs/images/`](docs/images/) | The pictures of this page and the script that draws them |
| `run_study.sh` | Runs the whole analysis from start to end |

Each folder has its own short README.

<details>
<summary><b>Which script produced which result?</b></summary>

| Result on this page | Scripts in `code/steps/` | Numbers |
|---|---|---|
| 1. Biological against shuffled networks | `s03`, `s04`, `s05`; repeats: `s06` | [`T1`](tables/T1_network_comparisons.csv), [`T3`](tables/T3_sensitivity_analyses.csv) |
| 2. Network swapped after training | `s17`, `s20` | [`outputs/graph_swap/`](outputs/graph_swap/) |
| 3. Simulated signals; 50 random networks | `s11` and its variants; `s10` | [`outputs/positive_control/`](outputs/positive_control/), [`outputs/null/`](outputs/null/) |
| 4. When a network can help | `s14`, `s15`, `s16`, `s19` | [`T4`](tables/T4_boundary_conditions.csv), [`T5`](tables/T5_boundary_map_cells.csv) |
| 5. Gene importance | `s12`, `s13` | [`outputs/interpret_rev1/`](outputs/interpret_rev1/) |
| 6. All models | `s03`, `s05` | [`T2`](tables/T2_model_performance.csv) |

</details>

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

> [!NOTE]
> You do not need to run anything to check the numbers: every result is already in [`tables/`](tables/) and
> [`outputs/`](outputs/). Reactome updates its download file with each release, so the script may report a different
> checksum for that one file.

## Data

All data are public. TCGA-HNSC expression and clinical data come from the UCSC Xena hub and the TCGA Pan-Cancer
Clinical Data Resource; the gene networks come from STRING v12 and Reactome. The exact download links are in
[`scripts/download_data.sh`](scripts/download_data.sh).

| Source | What we take from it | What it is used for |
|---|---|---|
| **TCGA-HNSC** | Expression of 14,484 genes; age, sex, stage, tumour site, HPV, smoking, radiotherapy and pathology | The real patients |
| **TCGA Pan-Cancer Clinical Data Resource** | Progression-free interval: time until the cancer progresses or returns | The outcome to predict |
| **STRING v12** | Links between genes with a confidence score of at least 0.7 | Main network |
| **Reactome** | Two genes are linked if they share a pathway of at most 100 genes | Second network |
| **TCGA Pan-Cancer expression** | 8,185 patients, 2,000 genes | Simulations with up to 6,000 training patients |

In each training round, the model gets the **2,000 genes that vary most** among the training patients. The checked
patients play no part in that choice.

<details>
<summary><b>Who are the patients?</b></summary>

| | Development | Test |
|---|---|---|
| Patients | 415 | 104 |
| Progressed | 158 (38%) | 39 (38%) |
| Median follow-up, months | 17.9 | 19.7 |
| Median age, years | 61 | 59 |
| Male | 315 (76%) | 68 (65%) |
| Oral cavity | 244 (59%) | 70 (67%) |
| Larynx | 100 (24%) | 16 (15%) |
| Oropharynx | 64 (15%) | 15 (14%) |
| Clinical stage IV | 229 (55%) | 54 (52%) |
| HPV status unknown | 319 (77%) | 79 (76%) |

Full table: [`tables/T6_cohort.csv`](tables/T6_cohort.csv).

</details>

> [!WARNING]
> **Two gaps in the data.** HPV status, an important factor in this cancer, is unknown for about three in four patients.
> And about one third of the 2,000 genes have no STRING link at the main threshold, so the main network can
> tell the model nothing about them.

## Limitations

One public cohort and one endpoint, without an external validation cohort; small gains (a few hundredths of the
C-index) cannot be ruled out; the simulations cover the signal types we tested, not every possible one.

> [!IMPORTANT]
> **What was planned, and what came later.** The data, the split, the model settings, the main comparisons and the first
> gene-importance analysis were fixed before any result was seen. The other checks, including all simulations, were
> **added after seeing results**. The test set was never used for training, but it was looked at **five times**, each
> time for newly added analyses, and one setting (the penalty range of the network-penalised Cox model) was changed after
> such a look. The rule behind the map in result 4 was also written after its results were known, so read that map as
> exploratory. Every analysis that was run is reported.

## Citation and licence

A manuscript describing this study is being submitted for peer review. Until it is published, please cite this
repository with the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).
The code is released under the [MIT License](LICENSE); the input data remain under the terms of their providers.
