"""Step 11 (revision 1): semi-synthetic positive control.

On the real development-set expression matrix, survival times are simulated from a planted signal:
  (a) 'module': the mean standardized expression of a connected STRING neighbourhood of 30 genes;
  (b) 'scattered': the mean of 30 genes chosen at random among the modelled genes, with no STRING links required.
eta = beta * z(signal); T ~ Exponential(lambda0 * exp(eta)); independent exponential censoring tuned to about
62% censoring (as in the real cohort). Event times are scaled to the real median follow-up.
The GCN with STRING, shuffled and no network is trained on repeat-0 folds (five folds) of each dataset.
A network benefit should appear for (a) but not (b) if the pipeline can detect one at this sample size.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from hgg.data import load_processed, PROC, ROOT
from hgg.experiment import run_fit
from hgg.graphs import string_edges, edge_index
from hgg.metrics import harrell_c

OUT = ROOT / 'outputs' / 'positive_control'
OUT.mkdir(parents=True, exist_ok=True)
expr, clin = load_processed()
S = pd.read_csv(PROC / 'splits.csv')
dev_ids = S[S.set == 'dev'].drop_duplicates('patient').patient.tolist()
d0 = S[(S.set == 'dev') & (S.repeat == 0)]
X = expr.loc[dev_ids]
genes = list(X.var().sort_values(ascending=False).index[:2000])  # label-free universe
Z = (X[genes] - X[genes].mean()) / X[genes].std()
ei = edge_index(string_edges(700), genes)
nbr = {i: set() for i in range(len(genes))}
for u, v in ei.T:
    nbr[u].add(v)
BETAS = [0.5, 1.0]
NSIM = 5
SIZE = 30


def module(rng):
    """Breadth-first neighbourhood of SIZE connected genes around a random seed gene of degree >= 5."""
    cands = [i for i in nbr if len(nbr[i]) >= 5]
    while True:
        s = rng.choice(cands)
        seen, q = [s], [s]
        while q and len(seen) < SIZE:
            u = q.pop(0)
            for v in rng.permutation(sorted(nbr[u])):
                if v not in seen:
                    seen.append(v)
                    q.append(v)
                if len(seen) >= SIZE:
                    break
        if len(seen) == SIZE:
            return [genes[i] for i in seen]


def simulate(kind, beta, j):
    rng = np.random.default_rng(1000 * j + int(10 * beta) + (0 if kind == 'module' else 500))
    gs = module(rng) if kind == 'module' else list(rng.choice(genes, SIZE, replace=False))
    sig = Z[gs].mean(1)
    eta = beta * (sig - sig.mean()) / sig.std()
    t_ev = rng.exponential(1.0 / np.exp(eta))
    u = rng.exponential(1.0, len(eta))          # censoring draws; scale tuned so about 62% are censored
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if np.mean(u * mid < t_ev) > 0.62 else (lo, mid)
    c = u * np.sqrt(lo * hi)
    t = np.minimum(t_ev, c)
    e = (t_ev <= c).astype(int)
    t = t / np.median(t) * clin.loc[dev_ids, 'pfi_time'].median()
    cl = clin.loc[dev_ids].copy()
    cl['sim_time'], cl['sim_event'] = np.maximum(t, 1.0), e
    cl['eta'] = np.asarray(eta)
    return cl, gs


def one(kind, beta, j, g, f):
    fn = OUT / f'{kind}_b{beta}_j{j}_{g}_f{f}.npy'
    if fn.exists():
        return
    import torch
    torch.set_num_threads(2)
    cl, _ = simulate(kind, beta, j)
    te, tr = d0[d0.fold == f].patient.tolist(), d0[d0.fold != f].patient.tolist()
    r = run_fit(f'gcn_{g}', expr, cl, tr, te, seed=7000 + 10 * j + f, time_col='sim_time', event_col='sim_event')
    np.save(fn, np.array([harrell_c(cl.loc[te, 'sim_time'], cl.loc[te, 'sim_event'], r['risk_te'])]))


if __name__ == '__main__':
    jobs = [(k, b, j, g, f) for k in ('module', 'scattered') for b in BETAS for j in range(NSIM)
            for g in ('string', 'shuffled', 'empty') for f in range(5)]
    Parallel(n_jobs=10)(delayed(one)(*x) for x in jobs)

    rows = []
    for k in ('module', 'scattered'):
        for b in BETAS:
            for j in range(NSIM):
                cl, gs = simulate(k, b, j)
                ev = float(cl.sim_event.mean())
                orc = np.mean([harrell_c(cl.loc[d0[d0.fold == f].patient, 'sim_time'],
                                         cl.loc[d0[d0.fold == f].patient, 'sim_event'],
                                         cl.loc[d0[d0.fold == f].patient, 'eta']) for f in range(5)])
                rows.append({'signal': k, 'beta': b, 'sim': j, 'graph': 'oracle', 'cindex': orc, 'event_rate': ev})
                for g in ('string', 'shuffled', 'empty'):
                    c = np.mean([float(np.load(OUT / f'{k}_b{b}_j{j}_{g}_f{f}.npy')[0]) for f in range(5)])
                    rows.append({'signal': k, 'beta': b, 'sim': j, 'graph': g, 'cindex': c, 'event_rate': ev})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'positive_control_runs.csv', index=False)
    W = R.pivot_table(index=['signal', 'beta', 'sim'], columns='graph', values='cindex').reset_index()
    W['string_minus_shuffled'] = W['string'] - W['shuffled']
    W['string_minus_empty'] = W['string'] - W['empty']
    summ = W.groupby(['signal', 'beta'])[['string', 'shuffled', 'empty', 'string_minus_shuffled', 'string_minus_empty']].agg(['mean', 'std'])
    summ.to_csv(OUT / 'positive_control_summary.csv')
    print(summ.round(3).to_string())
    print('event rate', R.event_rate.mean().round(3))
