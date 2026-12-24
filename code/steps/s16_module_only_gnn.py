"""Step 16 (revision 7): locate the GNN failure. GNNs on the 30 module genes only (nodes = module genes; edges = the
STRING edges among them, a degree-preserving shuffle, or none), on the pan-cancer decorrelated edge-product datasets
(beta = 2; n_train = 1,000 and 6,000; same 2,000 test patients), with the main regularisation and a lighter one
(dropout 0, weight decay 1e-4, patience 80, up to 1,500 epochs). If the GNNs learn the signal here, their failure on
2,000 genes is one of finding the module; if not, it is one of learning the interaction.
"""
import io
import contextlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
with contextlib.redirect_stdout(io.StringIO()):
    import s14_positive_control_scale as S
from hgg.experiment import run_fit
from hgg.metrics import harrell_c
from hgg.train import NN_CFG, device_for

OUT = S.OUT / 'module_only'
OUT.mkdir(parents=True, exist_ok=True)
CFGS = {'main': NN_CFG, 'light': dict(NN_CFG, dropout=0.0, weight_decay=1e-4, patience=80, max_epochs=1500)}
VAR = [f'{k}_{g}' for k in ('gcn', 'gcnpool', 'sage', 'gat') for g in ('string', 'shuffled', 'empty')]
dev = device_for(6.0)
rows = []
for j in range(S.NSIM):
    ex, cl, test, train_all, ne = S.build(j)
    rng = np.random.default_rng(21000 + j)
    gs = [S.genes[i] for i in S.module(rng)]
    exm = ex[gs]
    for n in (330, 1000, 6000):
        tr = train_all[:n]
        for cname, cfg in CFGS.items():
            for v in VAR:
                fn = OUT / f'j{j}_n{n}_{cname}_{v}.npy'
                if not fn.exists():
                    r = run_fit(v, exm, cl, tr, test, seed=41000 + 10 * j, n_genes=len(gs), device=dev, cfg=cfg,
                                time_col='sim_time', event_col='sim_event')
                    np.save(fn, np.array([harrell_c(cl.loc[test, 'sim_time'], cl.loc[test, 'sim_event'], r['risk_te']),
                                          harrell_c(cl.loc[tr, 'sim_time'], cl.loc[tr, 'sim_event'], r['risk_tr']),
                                          r.get('n_edges', 0)]))
                    if dev == 'cuda':
                        torch.cuda.empty_cache()
                z = np.load(fn)
                rows.append({'sim': j, 'n_train': n, 'cfg': cname, 'model': v, 'cindex': float(z[0]),
                             'train_cindex': float(z[1]), 'n_edges': float(z[2])})
        print(f'sim {j} done', flush=True)
R = pd.DataFrame(rows)
R.to_csv(OUT / 'runs.csv', index=False)
print(R.pivot_table(index='model', columns=['cfg', 'n_train'], values='cindex').round(3).to_string())
