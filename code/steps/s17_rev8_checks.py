"""Step 17 (revision 8):
 (a) pan-cancer decorrelated edge-product control: GNNs on all 2,000 genes with LIGHT regularisation (separates
     localisation from regularisation; s14 used the main settings);
 (b) real data: do trained GNN predictions depend on the edges? GCN and SAGE trained on the development set with STRING
     (5 seeds); test-set risks recomputed with the adjacency swapped for a shuffled copy or removed (no retraining).
"""
import io
import contextlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
with contextlib.redirect_stdout(io.StringIO()):
    import s14_positive_control_scale as S
from hgg.data import load_processed, PROC, ROOT
from hgg.experiment import run_fit
from hgg.graphs import string_edges, edge_index, shuffle_degree_preserving
from hgg.metrics import harrell_c
from hgg.models import norm_adj, mean_adj
from hgg.train import NN_CFG, device_for, predict

dev = device_for(6.0)
LIGHT = dict(NN_CFG, dropout=0.0, weight_decay=1e-4, patience=80, max_epochs=1500)
OUT = S.OUT / 'light_full'
OUT.mkdir(parents=True, exist_ok=True)
rows = []
for j in range(S.NSIM):
    ex, cl, test, train_all, ne = S.build(j)
    for n in (1000, 6000):
        tr = train_all[:n]
        for v in ['gcn_string', 'gcn_shuffled', 'gcn_empty', 'sage_string', 'sage_shuffled', 'sage_empty',
                  'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty']:
            fn = OUT / f'j{j}_n{n}_{v}.npy'
            if not fn.exists():
                r = run_fit(v, ex, cl, tr, test, seed=51000 + 10 * j, n_genes=2000, device=dev, cfg=LIGHT,
                            time_col='sim_time', event_col='sim_event')
                np.save(fn, np.array([harrell_c(cl.loc[test, 'sim_time'], cl.loc[test, 'sim_event'], r['risk_te'])]))
                if dev == 'cuda':
                    torch.cuda.empty_cache()
            rows.append({'sim': j, 'n_train': n, 'model': v, 'cindex': float(np.load(fn)[0])})
    print(f'(a) sim {j} done', flush=True)
A = pd.DataFrame(rows)
A.to_csv(OUT / 'runs.csv', index=False)
print(A.pivot_table(index='model', columns='n_train', values='cindex').round(3).to_string(), flush=True)

# (b) graph swap at prediction time on the real data
OUTB = ROOT / 'outputs' / 'graph_swap'
OUTB.mkdir(parents=True, exist_ok=True)
expr, clin = load_processed()
Sp = pd.read_csv(PROC / 'splits.csv')
dv = Sp[Sp.set == 'dev'].drop_duplicates('patient').patient.tolist()
te = Sp[Sp.set == 'test'].patient.tolist()
t_te, e_te = clin.loc[te, 'pfi_time'], clin.loc[te, 'pfi']
rows = []
for kind in ('gcn', 'sage'):
    for s in (11, 22, 33, 44, 55):
        r = run_fit(f'{kind}_string', expr, clin, dv, te, seed=s, return_model=True)
        m = r['model'].cpu()
        genes = list(r['genes'])
        ei = edge_index(string_edges(700), genes)
        base = predict(m, r['Xte'])
        out = {'model': kind, 'seed': s, 'c_string': harrell_c(t_te, e_te, base)}
        for lab, e2 in (('shuffled', shuffle_degree_preserving(ei, len(genes), seed=900 + s)), ('none', np.zeros((2, 0), int))):
            e2 = torch.as_tensor(e2)
            m.A = norm_adj(e2, len(genes), 'cpu') if kind == 'gcn' else mean_adj(e2, len(genes), 'cpu')
            rr = predict(m, r['Xte'])
            out[f'c_{lab}'] = harrell_c(t_te, e_te, rr)
            out[f'rho_{lab}'] = spearmanr(base, rr)[0]
        rows.append(out)
        print(out, flush=True)
B = pd.DataFrame(rows)
B.to_csv(OUTB / 'graph_swap.csv', index=False)
print(B.groupby('model').mean(numeric_only=True).round(3).to_string())
