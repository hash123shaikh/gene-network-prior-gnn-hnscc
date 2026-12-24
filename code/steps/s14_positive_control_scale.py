"""Step 14 (revision 5): does the decorrelated edge-product positive control pass at larger sample sizes?

Uses the TCGA pan-cancer expression (EB++ adjusted RNA-seq, ~10,000 primary tumours; log2(x+1)) so that training sets
far larger than TCGA-HNSC are possible. Gene universe: genes in STRING (score >= 400) with mean log2 expression >= 1,
2,000 most variable. For each simulated dataset: a connected 30-gene STRING (>= 700) neighbourhood; the module genes
are replaced by independent standard normal draws (rescaled to each gene's mean and SD); eta = beta * z(mean over the
module's STRING edges of z_i z_j), beta = 2; exponential event times, about 62% censoring. A fixed random test set of
2,000 patients; nested random training sets of 330, 1,000, 3,000 and 6,000 patients.
Models: GCN (per-gene readout), pooled GCN and SAGE, each with STRING, shuffled and no network; ridge Cox.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from hgg.data import RAW, PROC, ROOT
from hgg.experiment import run_fit
from hgg.graphs import string_edges, edge_index
from hgg.metrics import harrell_c
from hgg.train import device_for

OUT = ROOT / 'outputs' / 'positive_control' / 'scale'
OUT.mkdir(parents=True, exist_ok=True)
SIZES = [330, 1000, 3000, 6000]
NTEST = 2000
NSIM = 3
BETA = 2.0
VAR = ['gcn_string', 'gcn_shuffled', 'gcn_empty', 'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty',
       'sage_string', 'sage_shuffled', 'sage_empty', 'ridge']

cache = PROC / 'pancan_top2000.pkl'
if cache.exists():
    X = pd.read_pickle(cache)
else:
    df = pd.read_csv(RAW / 'tcga_pancan' / 'EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv', sep='\t',
                     index_col=0, dtype={0: str})
    df.index = df.index.str.split('|').str[0]
    df = df[(df.index != '?') & ~df.index.duplicated()]
    keep = [c for c in df.columns if c[13:15] == '01']
    df = df[keep]
    df.columns = df.columns.str[:12]
    df = df.loc[:, ~df.columns.duplicated()]
    df = np.log2(df.clip(lower=0).astype(np.float32) + 1)
    e4 = string_edges(400)
    genes = [g for g in df.index if g in set(e4.a) | set(e4.b)]
    df = df.loc[genes]
    df = df[df.mean(1) >= 1.0]
    df = df.loc[df.var(1).sort_values(ascending=False).index[:2000]]
    X = df.T.dropna(axis=0)
    X.to_pickle(cache)
print('pan-cancer matrix', X.shape, flush=True)
genes = list(X.columns)
Z = (X - X.mean()) / X.std()
ei = edge_index(string_edges(700), genes)
nbr = {i: set() for i in range(len(genes))}
for u, v in ei.T:
    nbr[u].add(v)


def module(rng, size=30):
    cands = [i for i in nbr if len(nbr[i]) >= 5]
    while True:
        s = rng.choice(cands)
        seen, q = [s], [s]
        while q and len(seen) < size:
            u = q.pop(0)
            for v in rng.permutation(sorted(nbr[u])):
                if v not in seen:
                    seen.append(v)
                    q.append(v)
                if len(seen) >= size:
                    break
        if len(seen) == size:
            return seen


def build(j):
    rng = np.random.default_rng(21000 + j)
    ms = module(rng)
    gs = [genes[i] for i in ms]
    edges = [(genes[u], genes[v]) for u, v in ei.T if u < v and u in set(ms) and v in set(ms)]
    ex = X.copy()
    Zm = pd.DataFrame(rng.standard_normal((len(X), len(gs))), index=X.index, columns=gs)
    for g in gs:
        ex[g] = (X[g].mean() + X[g].std() * Zm[g]).astype(np.float32)
    sig = np.mean([Zm[a].to_numpy() * Zm[b].to_numpy() for a, b in edges], axis=0)
    eta = BETA * (sig - sig.mean()) / sig.std()
    t_ev = rng.exponential(1.0 / np.exp(eta))
    u = rng.exponential(1.0, len(eta))
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if np.mean(u * mid < t_ev) > 0.62 else (lo, mid)
    c = u * np.sqrt(lo * hi)
    t, e = np.minimum(t_ev, c), (t_ev <= c).astype(int)
    cl = pd.DataFrame({'sim_time': np.maximum(t / np.median(t) * 600.0, 1.0), 'sim_event': e, 'eta': eta}, index=X.index)
    order = rng.permutation(len(X))
    test = list(X.index[order[:NTEST]])
    train_all = list(X.index[order[NTEST:]])
    return ex, cl, test, train_all, len(edges)


rows = []
dev = device_for(6.0)
print('device', dev, flush=True)
for j in range(NSIM):
    ex, cl, test, train_all, ne = build(j)
    orc = harrell_c(cl.loc[test, 'sim_time'], cl.loc[test, 'sim_event'], cl.loc[test, 'eta'])
    rows.append({'sim': j, 'n_train': 0, 'model': 'oracle', 'cindex': orc, 'module_edges': ne})
    for n in SIZES:
        tr = train_all[:n]
        for v in VAR:
            fn = OUT / f'j{j}_n{n}_{v}.npy'
            if not fn.exists():
                d = dev if v != 'ridge' else 'cpu'
                r = run_fit(v, ex, cl, tr, test, seed=31000 + 10 * j, n_genes=2000, device=d,
                            time_col='sim_time', event_col='sim_event')
                np.save(fn, np.array([harrell_c(cl.loc[test, 'sim_time'], cl.loc[test, 'sim_event'], r['risk_te'])]))
                if d == 'cuda':
                    torch.cuda.empty_cache()
            c = float(np.load(fn)[0])
            rows.append({'sim': j, 'n_train': n, 'model': v, 'cindex': c, 'module_edges': ne})
            print(f'sim {j} n={n} {v}: C={c:.3f}', flush=True)
R = pd.DataFrame(rows)
R.to_csv(OUT / 'runs.csv', index=False)
P = R[R.model != 'oracle'].pivot_table(index='model', columns='n_train', values='cindex')
print(P.round(3).to_string())
W = R[R.model != 'oracle'].pivot_table(index=['n_train', 'sim'], columns='model', values='cindex')
for fam in ('gcn', 'gcnpool', 'sage'):
    d1 = (W[f'{fam}_string'] - W[f'{fam}_shuffled']).groupby(level=0).mean()
    d2 = (W[f'{fam}_string'] - W[f'{fam}_empty']).groupby(level=0).mean()
    print(fam, 'STRING-shuffled', d1.round(3).to_dict(), 'STRING-none', d2.round(3).to_dict())
print('oracle', R[R.model == 'oracle'].cindex.mean().round(3))
