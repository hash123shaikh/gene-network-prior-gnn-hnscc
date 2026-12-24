"""Step 20 (revision 11): graph swap at prediction time for the pooled GCN and the GAT (real data, test set; five
single-seed models each, same seeds and shuffles as s17), so that edge use is checked for every GNN type."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from hgg.data import load_processed, PROC, ROOT
from hgg.experiment import run_fit
from hgg.graphs import string_edges, edge_index, shuffle_degree_preserving
from hgg.metrics import harrell_c
from hgg.models import norm_adj
from hgg.train import predict

OUT = ROOT / 'outputs' / 'graph_swap'
expr, clin = load_processed()
Sp = pd.read_csv(PROC / 'splits.csv')
dv = Sp[Sp.set == 'dev'].drop_duplicates('patient').patient.tolist()
te = Sp[Sp.set == 'test'].patient.tolist()
t_te, e_te = clin.loc[te, 'pfi_time'], clin.loc[te, 'pfi']
rows = []
for kind in ('gcnpool', 'gat'):
    for s in (11, 22, 33, 44, 55):
        r = run_fit(f'{kind}_string', expr, clin, dv, te, seed=s, return_model=True)
        m = r['model'].cpu()
        m.edge_index = m.edge_index.cpu()
        genes = list(r['genes'])
        ei = edge_index(string_edges(700), genes)
        base = predict(m, r['Xte'])
        out = {'model': kind, 'seed': s, 'c_string': harrell_c(t_te, e_te, base)}
        for lab, e2 in (('shuffled', shuffle_degree_preserving(ei, len(genes), seed=900 + s)), ('none', np.zeros((2, 0), int))):
            e2 = torch.as_tensor(e2, dtype=torch.long)
            if kind == 'gat':
                m.edge_index = e2
            else:
                m.A = norm_adj(e2, len(genes), 'cpu')
            rr = predict(m, r['Xte'])
            out[f'c_{lab}'] = harrell_c(t_te, e_te, rr)
            out[f'rho_{lab}'] = spearmanr(base, rr)[0]
        rows.append(out)
        print(out, flush=True)
B = pd.DataFrame(rows)
B.to_csv(OUT / 'graph_swap_rev11.csv', index=False)
print(B.groupby('model').mean(numeric_only=True).round(3).to_string())
