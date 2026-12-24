"""Step 11f (revision 6): sensitivity of the edge-product Cox-LASSO at the real cohort size: the decorrelated
edge-product controls of s11d (TCGA-HNSC expression, ~330 training patients per fold), true vs shuffled edges."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import s11d_positive_control_decorrelated as D

V = ['eplasso_string', 'eplasso_shuffled']
if __name__ == '__main__':
    jobs = [(b, j, v, f) for b in D.BETAS for j in range(D.NSIM) for v in V for f in range(5)]
    Parallel(n_jobs=12)(delayed(D.one)(*x) for x in jobs)
    rows = []
    for b in D.BETAS:
        for j in range(D.NSIM):
            for v in V:
                c = np.mean([float(np.load(D.OUT / f'b{b}_j{j}_{v}_f{f}.npy')[0]) for f in range(5)])
                rows.append({'beta': b, 'sim': j, 'model': v, 'cindex': c})
    R = pd.DataFrame(rows)
    R.to_csv(D.OUT / 'edgeprod_runs.csv', index=False)
    W = R.pivot_table(index=['beta', 'sim'], columns='model', values='cindex')
    d = W['eplasso_string'] - W['eplasso_shuffled']
    print(R.pivot_table(index='model', columns='beta', values='cindex').round(3).to_string())
    print('STRING-shuffled by beta:', d.groupby(level=0).agg(['mean', 'std', lambda x: int((x > 0).sum())]).round(3).to_dict())
