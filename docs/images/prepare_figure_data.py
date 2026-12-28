#!/usr/bin/env python3
"""Collect what draw_figures.py cannot read from tables/ and outputs/: the patient counts at each step, and the links of
one gene in the STRING network and in a shuffled copy. Needs the downloaded data and steps 1 and 2 of run_study.sh.

Run in the genegraph environment:  python docs/images/prepare_figure_data.py
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from hgg.data import PROC, RAW, load_processed
from hgg.graphs import edge_index, shuffle_degree_preserving, string_edges
from hgg.train import select_genes

GENE = "KRT14"      # a keratin of squamous cells, the cell type of this cancer

with gzip.open(RAW / "tcga_hnsc" / "HNSC_HiSeqV2.gz", "rt") as f:
    samples = pd.Series(f.readline().rstrip("\n").split("\t")[1:])
kind = samples.str[13:15].value_counts()
expr, clin = load_processed()
splits = pd.read_csv(PROC / "splits.csv").drop_duplicates("patient").set_index("patient").set
flow = dict(samples=len(samples), normal=int(kind["11"]), metastasis=int(kind["06"]), primary=int(kind["01"]),
            patients=len(clin), events=int(clin.pfi.sum()))
for s in ("dev", "test"):
    p = splits.index[splits == s]
    flow[s], flow[s + "_events"] = len(p), int(clin.loc[p, "pfi"].sum())
pancan = pd.read_pickle(PROC / "pancan_top2000.pkl")
flow["pancan"] = len(pancan)

genes = list(select_genes(expr.loc[splits.index[splits == "dev"]], 2000))
real = edge_index(string_edges(700), genes)
shuffled = shuffle_degree_preserving(real, len(genes), seed=0)
i = genes.index(GENE)
links = {name: sorted(genes[j] for j in e[1][e[0] == i]) for name, e in (("string", real), ("shuffled", shuffled))}
out = dict(flow=flow, gene=GENE, links=links)
(Path(__file__).parent / "figure_data.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
