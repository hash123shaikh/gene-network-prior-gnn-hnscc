"""Step 11e (revision 4): Laplacian Cox on the smooth (network-mean) positive controls of s11 and s11b, the signals a
Laplacian penalty is designed for. Same simulated datasets and folds; ridge Cox is the no-network control."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import s11_positive_control as P
import s11b_positive_control_noisy as B

OUT = P.OUT / 'laplacian_smooth'
OUT.mkdir(parents=True, exist_ok=True)
VAR = ['lapcox_string', 'lapcox_shuffled', 'ridge']
CASES = [('mean', 1.0), ('noisy', 1.0), ('noisy', 2.0), ('noisy', 4.0)]


def data(kind, val, j):
    if kind == 'mean':
        cl, _ = P.simulate('module', val, j)
        return P.expr, cl
    return B.build('module', val, j)


def one(kind, val, j, v, f):
    fn = OUT / f'{kind}{val}_j{j}_{v}_f{f}.npy'
    if fn.exists():
        return
    ex, cl = data(kind, val, j)
    te, tr = P.d0[P.d0.fold == f].patient.tolist(), P.d0[P.d0.fold != f].patient.tolist()
    r = P.run_fit(v, ex, cl, tr, te, seed=15000 + 10 * j + f, time_col='sim_time', event_col='sim_event')
    np.save(fn, np.array([P.harrell_c(cl.loc[te, 'sim_time'], cl.loc[te, 'sim_event'], r['risk_te']), r['alpha'], r['lap']]))


if __name__ == '__main__':
    jobs = [(k, v_, j, m, f) for k, v_ in CASES for j in range(5) for m in VAR for f in range(5)]
    Parallel(n_jobs=8)(delayed(one)(*x) for x in jobs)
    rows = []
    for k, v_ in CASES:
        for j in range(5):
            for m in VAR:
                z = np.array([np.load(OUT / f'{k}{v_}_j{j}_{m}_f{f}.npy') for f in range(5)])
                rows.append({'case': f'{k} {v_:g}', 'sim': j, 'model': m, 'cindex': z[:, 0].mean(),
                             'lap_selected_gt0': float((z[:, 2] > 0).mean())})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'runs.csv', index=False)
    W = R.pivot_table(index=['case', 'sim'], columns='model', values='cindex')
    W['vs_shuffled'] = W['lapcox_string'] - W['lapcox_shuffled']
    W['vs_ridge'] = W['lapcox_string'] - W['ridge']
    print(W.groupby(level=0)[['lapcox_string', 'lapcox_shuffled', 'ridge', 'vs_shuffled', 'vs_ridge']].mean().round(3).to_string())
