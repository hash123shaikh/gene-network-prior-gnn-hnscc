"""Step 11b (revision 1): positive control in which neighbourhood averaging should help.

A connected STRING neighbourhood of 30 genes (as in s11) defines a latent factor L (mean z-score of the real genes).
The 30 genes' expression values are then replaced by noisy copies, x_g = L + sigma * noise, so each gene alone is a
poor measurement of L while their average is a good one. Survival is simulated from L (beta = 1.0) as in s11.
Same GCN variants and folds. If the STRING network lets the model average linked genes, STRING should beat
shuffled here; 'scattered' (30 random genes, same construction) is the negative control.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import s11_positive_control as P  # reuses data, module sampler and folds (runs nothing heavy on import)

OUT = P.OUT / 'noisy'
OUT.mkdir(parents=True, exist_ok=True)
SIGMAS = [1.0, 2.0, 4.0]
NSIM = 5


def build(kind, sigma, j):
    rng = np.random.default_rng(3000 * j + int(10 * sigma) + (0 if kind == 'module' else 777))
    gs = P.module(rng) if kind == 'module' else list(rng.choice(P.genes, P.SIZE, replace=False))
    L = P.Z[gs].mean(1)
    L = (L - L.mean()) / L.std()
    ex = P.expr.copy()
    sd_raw = P.X[gs].std()
    mu_raw = P.X[gs].mean()
    for g in gs:  # noisy copies on the original scale so that variance-based gene selection still keeps them
        ex.loc[P.dev_ids, g] = (mu_raw[g] + sd_raw[g] * (L + sigma * rng.standard_normal(len(L))) /
                                np.sqrt(1 + sigma ** 2)).to_numpy()
    eta = 1.0 * L.to_numpy()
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
    cl['sim_event'] = e
    cl['eta'] = eta
    return ex, cl


def one(kind, sigma, j, g, f):
    fn = OUT / f'{kind}_s{sigma}_j{j}_{g}_f{f}.npy'
    if fn.exists():
        return
    import torch
    torch.set_num_threads(2)
    ex, cl = build(kind, sigma, j)
    te, tr = P.d0[P.d0.fold == f].patient.tolist(), P.d0[P.d0.fold != f].patient.tolist()
    r = P.run_fit(f'gcn_{g}', ex, cl, tr, te, seed=9000 + 10 * j + f, time_col='sim_time', event_col='sim_event')
    np.save(fn, np.array([P.harrell_c(cl.loc[te, 'sim_time'], cl.loc[te, 'sim_event'], r['risk_te'])]))


if __name__ == '__main__':
    jobs = [(k, s, j, g, f) for k in ('module', 'scattered') for s in SIGMAS for j in range(NSIM)
            for g in ('string', 'shuffled', 'empty') for f in range(5)]
    Parallel(n_jobs=6)(delayed(one)(*x) for x in jobs)
    rows = []
    for k in ('module', 'scattered'):
        for s in SIGMAS:
            for j in range(NSIM):
                for g in ('string', 'shuffled', 'empty'):
                    c = np.mean([float(np.load(OUT / f'{k}_s{s}_j{j}_{g}_f{f}.npy')[0]) for f in range(5)])
                    rows.append({'signal': k, 'sigma': s, 'sim': j, 'graph': g, 'cindex': c})
                _, cl = build(k, s, j)
                orc = np.mean([P.harrell_c(cl.loc[P.d0[P.d0.fold == f].patient, 'sim_time'],
                                           cl.loc[P.d0[P.d0.fold == f].patient, 'sim_event'],
                                           cl.loc[P.d0[P.d0.fold == f].patient, 'eta']) for f in range(5)])
                rows.append({'signal': k, 'sigma': s, 'sim': j, 'graph': 'oracle', 'cindex': orc})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'runs.csv', index=False)
    W = R.pivot_table(index=['signal', 'sigma', 'sim'], columns='graph', values='cindex').reset_index()
    W['string_minus_shuffled'] = W['string'] - W['shuffled']
    W['string_minus_empty'] = W['string'] - W['empty']
    S = W.groupby(['signal', 'sigma'])[['string', 'shuffled', 'empty', 'string_minus_shuffled', 'string_minus_empty']].agg(['mean', 'std'])
    S.to_csv(OUT / 'summary.csv')
    print(S.round(3).to_string())
