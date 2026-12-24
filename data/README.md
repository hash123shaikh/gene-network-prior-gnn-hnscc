# Data

The input data are public but large, so they are **not stored here**. Download them with
`bash scripts/download_data.sh`; the script puts every file in `data/raw/` and checks it.

| File | What it is |
|---|---|
| `raw/SHA256SUMS` | Checksums of every input file, so you can be sure you have exactly the same data |
| `processed/splits.csv` | The fixed split of the 519 patients into development and test sets, and the cross-validation folds |

Sources: TCGA-HNSC gene expression and clinical data (UCSC Xena, TCGA Pan-Cancer Clinical Data Resource),
STRING v12 protein interactions, and Reactome pathways.
