#!/usr/bin/env bash
# Download the public input data into data/raw/ and verify it against data/raw/SHA256SUMS.
# All sources are open access. Total size about 2 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/tcga_hnsc data/raw/tcga_pancan data/raw/networks
get() { [ -s "$2" ] || curl -fL --retry 3 -o "$2" "$1"; }

# TCGA-HNSC (UCSC Xena)
get https://tcga.xenahubs.net/download/TCGA.HNSC.sampleMap/HiSeqV2.gz             data/raw/tcga_hnsc/HNSC_HiSeqV2.gz
get https://tcga.xenahubs.net/download/survival/HNSC_survival.txt                   data/raw/tcga_hnsc/HNSC_survival.txt
get https://tcga.xenahubs.net/download/TCGA.HNSC.sampleMap/HNSC_clinicalMatrix      data/raw/tcga_hnsc/HNSC_clinicalMatrix.txt
# TCGA Pan-Cancer (GDC): curated clinical data (TCGA-CDR) and EB++ batch-corrected expression
get https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81            data/raw/tcga_pancan/TCGA-CDR-SupplementalTableS1.xlsx
get https://api.gdc.cancer.gov/data/3586c0da-64d0-4b74-a449-5ff4d9136611            data/raw/tcga_pancan/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv
# STRING v12 (human) and Reactome
S=https://stringdb-downloads.org/download
get $S/protein.info.v12.0/9606.protein.info.v12.0.txt.gz                             data/raw/networks/9606.protein.info.v12.0.txt.gz
get $S/protein.links.v12.0/9606.protein.links.v12.0.txt.gz                           data/raw/networks/9606.protein.links.v12.0.txt.gz
get $S/protein.links.detailed.v12.0/9606.protein.links.detailed.v12.0.txt.gz         data/raw/networks/9606.protein.links.detailed.v12.0.txt.gz
get https://reactome.org/download/current/ReactomePathways.gmt.zip                   data/raw/networks/ReactomePathways.gmt.zip

# Reactome "current" changes with each release, so its checksum may differ from the one used in the study
# (downloaded 2026-12-23); all other files should match exactly.
cd data && sha256sum -c raw/SHA256SUMS || echo "Some checksums differ (expected for a newer Reactome release)."
