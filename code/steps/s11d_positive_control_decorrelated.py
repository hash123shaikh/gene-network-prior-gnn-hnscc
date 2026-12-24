"""Step 11d (revision 4): positive control in which the true edges are necessary.

A connected 30-gene STRING neighbourhood (as in s11). The module genes' expression is replaced by independent standard
normal draws (rescaled to each gene's mean and SD), so that no linear term, marginal term or correlation with other
genes can stand in for their products. The planted risk is eta = beta * z(mean over the STRING edges inside the module
of z_i z_j). A linear Cox model should sit at chance; a model can only recover the signal by combining the two genes of
each true edge. Every architecture used on the real data is tested with STRING, shuffled and no network.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import s11_positive_control as P

OUT = P.OUT / 'decorrelated'
OUT.mkdir(parents=True, exist_ok=True)
BETAS = [1.0, 2.0]
NSIM = 8
VAR = ['gcn_string', 'gcn_shuffled', 'gcn_empty', 'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty',
       'sage_string', 'sage_shuffled', 'sage_empty', 'gat_string', 'gat_shuffled', 'gat_empty',
       'lapcox_string', 'lapcox_shuffled', 'ridge']


def build(beta, j):
    rng = np.random.default_rng(7000 * j + int(10 * beta))
    gs = P.module(rng)
    idx = {g: i for i, g in enumerate(P.genes)}
    ms = set(idx[g] for g in gs)
    edges = [(P.genes[u], P.genes[v]) for u, v in P.ei.T if u < v and u in ms and v in ms]
    ex = P.expr.copy()
    Zm = pd.DataFrame(rng.standard_normal((len(P.dev_ids), len(gs))), index=P.dev_ids, columns=gs)
    for g in gs:
        ex.loc[P.dev_ids, g] = (P.X[g].mean() + P.X[g].std() * Zm[g]).to_numpy()
    sig = np.mean([Zm[a].to_numpy() * Zm[b].to_numpy() for a, b in edges], axis=0)
    eta = beta * (sig - sig.mean()) / sig.std()
    t_ev = rng.exponential(1.0 / np.exp(eta))
    u = rng.exponential(1.0, len(eta))
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if np.mean(u * mid < t_ev) > 0.62 else (lo, mid)
    c = u * np.sqrt(lo * hi)
    t, e = np.minimum(t_ev, c), (t_ev <= c).astype(int)
    cl = P.clin.loc[P.dev_ids].copy()
    cl['sim_time'] = np.maximum(t / np.median(t) * P.clin.loc[P.dev_ids, 'pfi_time'].median(), 1.0)
    cl['sim_event'], cl['eta'] = e, eta
    return ex, cl, len(edges)


def one(beta, j, v, f):
    fn = OUT / f'b{beta}_j{j}_{v}_f{f}.npy'
    if fn.exists():
        return
    import torch
    torch.set_num_threads(2)
    ex, cl, _ = build(beta, j)
    te, tr = P.d0[P.d0.fold == f].patient.tolist(), P.d0[P.d0.fold != f].patient.tolist()
    r = P.run_fit(v, ex, cl, tr, te, seed=13000 + 10 * j + f, time_col='sim_time', event_col='sim_event')
    np.save(fn, np.array([P.harrell_c(cl.loc[te, 'sim_time'], cl.loc[te, 'sim_event'], r['risk_te'])]))


if __name__ == '__main__':
    jobs = [(b, j, v, f) for b in BETAS for j in range(NSIM) for v in VAR for f in range(5)]
    jobs.sort(key=lambda x: x[2].startswith('gat'), reverse=True)  # start slow GAT fits first
    Parallel(n_jobs=14)(delayed(one)(*x) for x in jobs)
    rows = []
    for b in BETAS:
        for j in range(NSIM):
            _, cl, ne = build(b, j)
            for v in VAR:
                c = np.mean([float(np.load(OUT / f'b{b}_j{j}_{v}_f{f}.npy')[0]) for f in range(5)])
                rows.append({'beta': b, 'sim': j, 'model': v, 'cindex': c, 'module_edges': ne})
            orc = np.mean([P.harrell_c(cl.loc[P.d0[P.d0.fold == f].patient, 'sim_time'],
                                       cl.loc[P.d0[P.d0.fold == f].patient, 'sim_event'],
                                       cl.loc[P.d0[P.d0.fold == f].patient, 'eta']) for f in range(5)])
            rows.append({'beta': b, 'sim': j, 'model': 'oracle', 'cindex': orc, 'module_edges': ne})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'runs.csv', index=False)
    print(R.pivot_table(index='beta', columns='model', values='cindex').round(3).T.to_string())
    W = R.pivot_table(index=['beta', 'sim'], columns='model', values='cindex')
    for fam, ctl in [('gcn', 'gcn_empty'), ('gcnpool', 'gcnpool_empty'), ('sage', 'sage_empty'), ('gat', 'gat_empty'),
                     ('lapcox', 'ridge')]:
        for b in BETAS:
            d1 = (W[f'{fam}_string'] - W[f'{fam}_shuffled']).xs(b)
            d2 = (W[f'{fam}_string'] - W[ctl]).xs(b)
            print(f'{fam} beta={b}: vs shuffled {d1.mean():+.3f} ({int((d1 > 0).sum())}/{len(d1)}), '
                  f'vs none {d2.mean():+.3f} ({int((d2 > 0).sum())}/{len(d2)})')
