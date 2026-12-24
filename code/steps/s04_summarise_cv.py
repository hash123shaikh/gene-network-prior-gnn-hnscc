"""Step 4: summarise CV C-indices and the pre-specified paired contrasts (corrected resampled t-test)."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from hgg.data import ROOT
from hgg.metrics import corrected_t

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='main')
a = ap.parse_args()
D = ROOT / 'outputs' / 'cv' / a.tag
rows = []
for m in sorted(p.name for p in D.iterdir() if p.is_dir()):
    for f in sorted((D / m).glob('r*_f*.npz')):
        z = np.load(f)
        rows.append({'model': m, 'fold': f.stem, 'cindex': float(z['cindex']),
                     'n_edges': int(z['n_edges']) if 'n_edges' in z else np.nan})
R = pd.DataFrame(rows)
R.to_csv(D / 'fold_cindex.csv', index=False)
summ = R.groupby('model').cindex.agg(['count', 'mean', 'std']).sort_values('mean', ascending=False)
summ.to_csv(D / 'summary.csv')
print(summ.round(3).to_string())

CONTRASTS = [('gcn_string', 'gcn_shuffled'), ('gcn_string', 'gcn_empty'), ('gcn_reactome', 'gcn_shuffled'),
             ('gcn_reactome', 'gcn_empty'), ('gat_string', 'gat_shuffled'), ('gat_string', 'gat_empty'),
             ('gcn_string', 'lasso_genes'), ('gcn_string', 'mlp'), ('gcn_empty', 'mlp'),
             ('lasso_clin_genes', 'clin_cox'), ('lasso_genes', 'clin_cox'),
             # revision 1
             ('gcn_reactome', 'gcn_reactomeshuffled'), ('sage_string', 'sage_shuffled'), ('sage_string', 'sage_empty'),
             ('gcn_stringexp', 'gcn_stringexpshuffled'), ('gcn_stringexp', 'gcn_empty'), ('gcn_string', 'rsf'),
             ('gat_string', 'rsf'),
             # revision 3
             ('lapcox_string', 'lapcox_shuffled'), ('lapcox_string', 'ridge'), ('gcnpool_string', 'gcnpool_shuffled'),
             ('gcnpool_string', 'gcnpool_empty'), ('clin_cox_path', 'clin_cox'), ('ridge', 'clin_cox_path'),
             ('gcn_string', 'clin_cox_path'),
             # revision 6
             ('eplasso_string', 'eplasso_shuffled'), ('eplasso_string', 'lasso_genes'),
             ('sage_string', 'sage_shuffled'), ('sage_string', 'sage_empty')]
PRIMARY = {('gcn_string', 'gcn_shuffled'), ('gcn_string', 'gcn_empty'), ('gat_string', 'gat_shuffled'),
           ('gat_string', 'gat_empty'), ('gcn_reactome', 'gcn_shuffled'), ('gcn_reactome', 'gcn_empty')}
from scipy import stats as _st
W = R.pivot(index='fold', columns='model', values='cindex')
n = 415
out = []
for x, y in CONTRASTS:
    if x in W and y in W:
        d = (W[x] - W[y]).dropna()
        if len(d) >= 5:
            m, lo, hi, p = corrected_t(d, n_train=n * 0.8, n_test=n * 0.2)
            se = (hi - m) / _st.t.ppf(0.975, len(d) - 1)
            mdd = (_st.t.ppf(0.975, len(d) - 1) + _st.t.ppf(0.80, len(d) - 1)) * se  # 80% power, two-sided 5%
            out.append({'contrast': f'{x} - {y}', 'k': len(d), 'diff': m, 'ci_lo': lo, 'ci_hi': hi, 'p': p,
                        'mdd80': mdd, 'primary': (x, y) in PRIMARY})
C = pd.DataFrame(out)
C.to_csv(D / 'contrasts.csv', index=False)
print(C.round(4).to_string(index=False))
