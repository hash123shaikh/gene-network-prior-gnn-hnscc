"""Step 3: 5x5 repeated CV for every model variant on the development set. Resumable (skips existing fits).

usage: python s03_cv.py [--models a,b] [--n_jobs 6] [--tag main] [--n_genes 2000] [--score 700] [--seed 0]
"""
import argparse
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from hgg.data import load_processed, PROC, ROOT
from hgg.experiment import ALL, REV1_MODELS, run_fit
from hgg.metrics import harrell_c
from hgg.train import NN_CFG

ap = argparse.ArgumentParser()
ap.add_argument('--models', default=','.join(ALL))
ap.add_argument('--n_jobs', type=int, default=6)
ap.add_argument('--tag', default='main')
ap.add_argument('--n_genes', type=int, default=2000)
ap.add_argument('--score', type=int, default=700)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--repeats', default='0,1,2,3,4')
ap.add_argument('--connected', action='store_true')
ap.add_argument('--cfg', default='default', choices=['default', 'alt', 'fixed', 'light'])
a = ap.parse_args()
# alternative a-priori configuration (sensitivity to training settings): wider, slower, longer patience
CFG = {'default': NN_CFG, 'alt': dict(NN_CFG, hidden=16, lr=1e-3, dropout=0.1, patience=80, max_epochs=600),
       'fixed': dict(NN_CFG, max_epochs=30, fixed_epochs=True),
       'light': dict(NN_CFG, dropout=0.0, weight_decay=1e-4, patience=80, max_epochs=1500)}[a.cfg]  # fixed: 30 epochs, no early stopping

OUT = ROOT / 'outputs' / 'cv' / a.tag
expr, clin = load_processed()
S = pd.read_csv(PROC / 'splits.csv')
dev = S[S.set == 'dev']
jobs = []
for m in a.models.split(','):
    for r in map(int, a.repeats.split(',')):
        for f in range(5):
            fn = OUT / m / f'r{r}_f{f}.npz'
            if not fn.exists():
                jobs.append((m, r, f, fn))
print(f'[{a.tag}] {len(jobs)} fits to run', flush=True)


def one(m, r, f, fn):
    import torch
    torch.set_num_threads(2)
    d = dev[dev.repeat == r]
    te = d[d.fold == f].patient.tolist()
    tr = d[d.fold != f].patient.tolist()
    t0 = time.time()
    try:
        res = run_fit(m, expr, clin, tr, te, seed=a.seed + 100 * r + f, n_genes=a.n_genes, string_score=a.score,
                      connected_only=a.connected, cfg=CFG)
    except Exception as ex:  # one failed fit must not stop the run; it is logged and reported
        return f'FAILED {m} r{r} f{f}: {type(ex).__name__}: {ex}'
    c = harrell_c(clin.loc[te, 'pfi_time'], clin.loc[te, 'pfi'], res['risk_te'])
    fn.parent.mkdir(parents=True, exist_ok=True)
    np.savez(fn, patients=np.array(te), risk=res['risk_te'], cindex=c, secs=time.time() - t0,
             **{k: v for k, v in res.items() if k in ('n_edges', 'n_nonzero', 'alpha', 'lap', 'n_genes', 'isolated', 'mean_degree', 'best_epoch', 'epochs_run', 'best_val_c')})
    return f'{m} r{r} f{f} C={c:.3f} {time.time() - t0:.0f}s'


for msg in Parallel(n_jobs=a.n_jobs, verbose=0, return_as='generator')(delayed(one)(*j) for j in jobs):
    print(msg, flush=True)
print('done', flush=True)
