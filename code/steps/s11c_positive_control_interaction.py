"""Step 11c (revision 3): positive control whose signal requires the true edges.

A connected 30-gene STRING neighbourhood (as in s11). The planted risk is the mean, over the STRING edges inside the
module, of the product of the two linked genes' z-scores: eta = beta * z(mean_{(i,j) in E_M} z_i z_j). The real
expression is unchanged. A per-gene linear readout or a linear Cox model cannot represent products, while message
passing followed by a nonlinearity can form neighbour products, but only along the true edges.
Models: GCN (per-gene readout), GCN with pooled readout, Laplacian Cox; each with STRING, shuffled and no network.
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

OUT = P.OUT / 'interaction'
OUT.mkdir(parents=True, exist_ok=True)
BETAS = [1.0, 2.0]
NSIM = 5
VAR = ['gcn_string', 'gcn_shuffled', 'gcn_empty', 'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty',
       'lapcox_string', 'lapcox_shuffled', 'ridge']


def simulate(beta, j):
    rng = np.random.default_rng(5000 * j + int(10 * beta))
    gs = P.module(rng)
    idx = {g: i for i, g in enumerate(P.genes)}
    ms = set(idx[g] for g in gs)
    edges = [(u, v) for u, v in P.ei.T if u < v and u in ms and v in ms]
    Zm = P.Z.to_numpy()
    sig = np.mean([Zm[:, u] * Zm[:, v] for u, v in edges], axis=0)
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
    return cl, len(edges)


def one(beta, j, v, f):
    fn = OUT / f'b{beta}_j{j}_{v}_f{f}.npy'
    if fn.exists():
        return
    import torch
    torch.set_num_threads(2)
    cl, _ = simulate(beta, j)
    te, tr = P.d0[P.d0.fold == f].patient.tolist(), P.d0[P.d0.fold != f].patient.tolist()
    r = P.run_fit(v, P.expr, cl, tr, te, seed=11000 + 10 * j + f, time_col='sim_time', event_col='sim_event')
    np.save(fn, np.array([P.harrell_c(cl.loc[te, 'sim_time'], cl.loc[te, 'sim_event'], r['risk_te'])]))


if __name__ == '__main__':
    jobs = [(b, j, v, f) for b in BETAS for j in range(NSIM) for v in VAR for f in range(5)]
    Parallel(n_jobs=12)(delayed(one)(*x) for x in jobs)
    rows = []
    for b in BETAS:
        for j in range(NSIM):
            cl, ne = simulate(b, j)
            for v in VAR:
                c = np.mean([float(np.load(OUT / f'b{b}_j{j}_{v}_f{f}.npy')[0]) for f in range(5)])
                rows.append({'beta': b, 'sim': j, 'model': v, 'cindex': c, 'module_edges': ne})
            orc = np.mean([P.harrell_c(cl.loc[P.d0[P.d0.fold == f].patient, 'sim_time'], cl.loc[P.d0[P.d0.fold == f].patient, 'sim_event'],
                                       cl.loc[P.d0[P.d0.fold == f].patient, 'eta']) for f in range(5)])
            rows.append({'beta': b, 'sim': j, 'model': 'oracle', 'cindex': orc, 'module_edges': ne})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'runs.csv', index=False)
    print(R.pivot_table(index='beta', columns='model', values='cindex').round(3).T.to_string())
    W = R.pivot_table(index=['beta', 'sim'], columns='model', values='cindex')
    for fam in ('gcn', 'gcnpool', 'lapcox'):
        d = W[f'{fam}_string'] - W[f'{fam}_shuffled']
        print(fam, 'string-shuffled by beta:', d.groupby(level=0).agg(['mean', 'std', lambda x: int((x > 0).sum())]).round(3).to_dict())
