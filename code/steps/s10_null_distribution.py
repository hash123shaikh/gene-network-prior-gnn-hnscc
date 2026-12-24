"""Step 10 (revision 1): empirical null over rewirings and training seeds.

K training seeds of the GCN on STRING, and K independent degree-preserving rewirings of STRING (each with its own
training seed), on the same 25 development folds. Each run gives a mean CV C-index; the STRING distribution is
compared with the shuffled distribution. This quantifies seed and rewiring variability (not patient sampling).
usage: python s10_null_distribution.py [--K 50] [--n_jobs 10] [--kind gcn]
"""
import argparse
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
from hgg.metrics import harrell_c

ap = argparse.ArgumentParser()
ap.add_argument('--K', type=int, default=50)
ap.add_argument('--n_jobs', type=int, default=10)
ap.add_argument('--kind', default='gcn')
a = ap.parse_args()
OUT = ROOT / 'outputs' / 'null' / a.kind
OUT.mkdir(parents=True, exist_ok=True)
expr, clin = load_processed()
S = pd.read_csv(PROC / 'splits.csv')
dev = S[S.set == 'dev']


def one(g, k, r, f):
    fn = OUT / f'{g}_k{k}_r{r}_f{f}.npy'
    if fn.exists():
        return
    import torch
    torch.set_num_threads(2)
    d = dev[dev.repeat == r]
    te, tr = d[d.fold == f].patient.tolist(), d[d.fold != f].patient.tolist()
    res = run_fit(f'{a.kind}_{g}', expr, clin, tr, te, seed=50000 + 1000 * k + 100 * r + f,
                  shuffle_seed=90000 + 1000 * k + 100 * r + f)
    np.save(fn, np.array([harrell_c(clin.loc[te, 'pfi_time'], clin.loc[te, 'pfi'], res['risk_te'])]))


jobs = [(g, k, r, f) for k in range(a.K) for g in ('string', 'shuffled') for r in range(5) for f in range(5)]
Parallel(n_jobs=a.n_jobs)(delayed(one)(*j) for j in jobs)

rows = []
for g in ('string', 'shuffled'):
    for k in range(a.K):
        c = [float(np.load(OUT / f'{g}_k{k}_r{r}_f{f}.npy')[0]) for r in range(5) for f in range(5)]
        rows.append({'graph': g, 'k': k, 'mean_c': np.mean(c)})
R = pd.DataFrame(rows)
R.to_csv(OUT / 'null_runs.csv', index=False)
s, h = R[R.graph == 'string'].mean_c.to_numpy(), R[R.graph == 'shuffled'].mean_c.to_numpy()
from scipy.stats import mannwhitneyu
summ = {'K': a.K, 'string_mean': s.mean(), 'string_sd': s.std(ddof=1), 'shuffled_mean': h.mean(), 'shuffled_sd': h.std(ddof=1),
        'diff': s.mean() - h.mean(), 'p_mw': mannwhitneyu(s, h).pvalue,
        'frac_shuffled_ge_string_mean': float((h >= s.mean()).mean()),
        'auc_string_gt_shuffled': float(np.mean([[x > y for y in h] for x in s]))}
pd.Series(summ).to_csv(OUT / 'null_summary.csv', header=['value'])
print(pd.Series(summ).round(4).to_string())
