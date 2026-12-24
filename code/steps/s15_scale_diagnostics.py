"""Step 15 (revision 6): why did the network models fail the decorrelated edge-product control?

On the pan-cancer simulated datasets of s14 (beta = 2; n_train = 1,000 and 6,000; same test set):
 (a) a method that uses the network explicitly: Cox-LASSO on the products z_i z_j of all STRING (>= 700) edge pairs
     among the 2,000 genes, with the true or a degree-preserving shuffled edge set (penalty by inner 3-fold CV);
 (b) GNNs with an oracle graph that contains only the planted module's edges (separates 'cannot find the module'
     from 'cannot compute products');
 (c) training versus test C-index of the main GNNs (does the model fit the training signal?);
 (d) the dense-network reference refitted with the main regularisation (dropout 0.3, patience 40).
"""
import io
import contextlib
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
with contextlib.redirect_stdout(io.StringIO()):
    import s14_positive_control_scale as S
from hgg.experiment import run_fit, _coxnet, _surv
from hgg.graphs import string_edges, edge_index, shuffle_degree_preserving
from hgg.metrics import harrell_c
from hgg.models import MLPCox
from hgg.train import fit_nn, predict, standardise, NN_CFG, device_for

OUT = S.OUT / 'diagnostics'
OUT.mkdir(parents=True, exist_ok=True)
dev = device_for(6.0)
rows = []
E = string_edges(700)
ei_all = edge_index(E, S.genes)
und = ei_all[:, ei_all[0] < ei_all[1]]
for j in range(S.NSIM):
    ex, cl, test, train_all, ne = S.build(j)
    rng = np.random.default_rng(21000 + j)
    ms = S.module(rng)
    gs = [S.genes[i] for i in ms]
    mod_edges = pd.DataFrame([(S.genes[u], S.genes[v]) for u, v in und.T if u in set(ms) and v in set(ms)], columns=['a', 'b'])
    Zall = ((ex - ex.loc[train_all].mean()) / ex.loc[train_all].std()).astype(np.float32)
    shuf = shuffle_degree_preserving(ei_all, len(S.genes), seed=500 + j)
    sund = shuf[:, shuf[0] < shuf[1]]
    for n in (1000, 6000):
        tr = train_all[:n]
        y = _surv(cl.loc[tr, 'sim_time'].to_numpy(float), cl.loc[tr, 'sim_event'].to_numpy(int))
        # (a) edge-product Cox-LASSO, true vs shuffled edges
        for lab, U in (('edgeprod_lasso_string', und), ('edgeprod_lasso_shuffled', sund)):
            fn = OUT / f'j{j}_n{n}_{lab}.npy'
            if not fn.exists():
                A = Zall.to_numpy()
                F = A[:, U[0]] * A[:, U[1]]
                idx_tr = [Zall.index.get_loc(p) for p in tr]
                idx_te = [Zall.index.get_loc(p) for p in test]
                mu, sd = F[idx_tr].mean(0), F[idx_tr].std(0) + 1e-6
                F = (F - mu) / sd
                m, _ = _coxnet(F[idx_tr], y, None, seed=j)
                r = m.predict(F[idx_te])
                np.save(fn, np.array([harrell_c(cl.loc[test, 'sim_time'], cl.loc[test, 'sim_event'], r), (m.coef_[:, 0] != 0).sum()]))
            z = np.load(fn)
            rows.append({'sim': j, 'n_train': n, 'model': lab, 'cindex': float(z[0]), 'extra': float(z[1])})
        # (b) oracle module-only graph and (c) train vs test C of the main GNNs
        for v in ('gcn_string', 'gcnpool_string', 'sage_string'):
            for lab, eo in ((v.replace('_string', '_moduleonly'), mod_edges), (v, None)):
                fn = OUT / f'j{j}_n{n}_{lab}.npy'
                if not fn.exists():
                    r = run_fit(v, ex, cl, tr, test, seed=31000 + 10 * j, n_genes=2000, device=dev,
                                time_col='sim_time', event_col='sim_event', edges_override=eo)
                    ctr = harrell_c(cl.loc[tr, 'sim_time'], cl.loc[tr, 'sim_event'], r['risk_tr'])
                    cte = harrell_c(cl.loc[test, 'sim_time'], cl.loc[test, 'sim_event'], r['risk_te'])
                    np.save(fn, np.array([cte, ctr, r.get('best_epoch', np.nan)]))
                    if dev == 'cuda':
                        torch.cuda.empty_cache()
                z = np.load(fn)
                rows.append({'sim': j, 'n_train': n, 'model': lab, 'cindex': float(z[0]), 'train_cindex': float(z[1]), 'extra': float(z[2])})
        # (d) dense reference with the main regularisation
        for lab, cols in (('mlp_module_mainreg', gs), ('mlp_all_mainreg', S.genes)):
            fn = OUT / f'j{j}_n{n}_{lab}.npy'
            if not fn.exists():
                Xtr, Xte = standardise(ex.loc[tr, cols], ex.loc[test, cols])
                m = fit_nn(lambda: MLPCox(len(cols), hidden=64, dropout=0.3), Xtr.to_numpy(np.float32),
                           cl.loc[tr, 'sim_time'].to_numpy(float), cl.loc[tr, 'sim_event'].to_numpy(int), 1, NN_CFG, 'cpu')
                np.save(fn, np.array([harrell_c(cl.loc[test, 'sim_time'], cl.loc[test, 'sim_event'], predict(m, Xte.to_numpy(np.float32)))]))
            rows.append({'sim': j, 'n_train': n, 'model': lab, 'cindex': float(np.load(fn)[0])})
        print(f'sim {j} n={n} done', flush=True)
R = pd.DataFrame(rows)
R.to_csv(OUT / 'runs.csv', index=False)
print(R.groupby(['model', 'n_train'])[['cindex', 'train_cindex', 'extra']].mean().round(3).to_string())
