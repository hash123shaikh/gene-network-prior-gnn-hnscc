"""Step 6: robustness and sensitivity of the network comparison (biological network minus its degree-preserving
shuffle, and minus no network), paired over the same 25 CV folds, corrected resampled t-test.

Settings: main GCN (2,000 genes, STRING >= 700, seed 0); 1,000 and 5,000 genes; STRING >= 400 and >= 900
(no-network fits are unaffected by the threshold, so the main ones are reused); mean of three training seeds;
connected genes only; STRING restricted to experimental/database evidence; Reactome with its own matched shuffle;
SAGE-style aggregation (separate self weight); GAT.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import stats
from hgg.data import ROOT
from hgg.metrics import corrected_t

CV = ROOT / 'outputs' / 'cv'
OUT = ROOT / 'outputs' / 'robustness'
OUT.mkdir(parents=True, exist_ok=True)


def folds(tag):
    if not (CV / tag).exists():
        return pd.DataFrame()
    rows = []
    for d in (CV / tag).iterdir():
        if d.is_dir():
            for f in d.glob('r*_f*.npz'):
                rows.append({'model': d.name, 'fold': f.stem, 'c': float(np.load(f)['cindex'])})
    return pd.DataFrame(rows).pivot(index='fold', columns='model', values='c') if rows else pd.DataFrame()


main = folds('main')
SET = [('Main analysis (GCN, STRING)', main, 'gcn_string', 'gcn_shuffled', 'gcn_empty')]
for tag, label in [('genes1000', '1,000 genes'), ('genes5000', '5,000 genes')]:
    SET.append((label, folds(tag), 'gcn_string', 'gcn_shuffled', 'gcn_empty'))
for tag, label in [('string400', 'STRING score ≥400'), ('string900', 'STRING score ≥900')]:
    W = folds(tag)
    if len(W):
        W['gcn_empty'] = main['gcn_empty']
    SET.append((label, W, 'gcn_string', 'gcn_shuffled', 'gcn_empty'))
seeds = [main] + [folds(t) for t in ('seed1000', 'seed2000')]
have_seeds = all(len(s) for s in seeds)
if have_seeds:
    common = sorted(set.intersection(*[set(s.columns) for s in seeds]))
    mean3 = sum(s[common] for s in seeds) / 3
    SET.append(('Mean of three training seeds', mean3, 'gcn_string', 'gcn_shuffled', 'gcn_empty'))
SET.append(('Connected genes only', folds('connected'), 'gcn_string', 'gcn_shuffled', 'gcn_empty'))
SET.append(('STRING experimental/database only', main, 'gcn_stringexp', 'gcn_stringexpshuffled', 'gcn_empty'))
SET.append(('Reactome with matched shuffle', main, 'gcn_reactome', 'gcn_reactomeshuffled', 'gcn_empty'))
SET.append(('SAGE-style aggregation', main, 'sage_string', 'sage_shuffled', 'sage_empty'))
SET.append(('Alternative training settings', folds('altcfg'), 'gcn_string', 'gcn_shuffled', 'gcn_empty'))
SET.append(('Fixed 30 epochs, no early stopping', folds('fixedep'), 'gcn_string', 'gcn_shuffled', 'gcn_empty'))
SET.append(('Light regularization (GCN)', folds('lightcfg'), 'gcn_string', 'gcn_shuffled', 'gcn_empty'))
SET.append(('Light regularization (SAGE)', folds('lightcfg'), 'sage_string', 'sage_shuffled', 'sage_empty'))
SET.append(('Light regularization (pooled GCN)', folds('lightcfg'), 'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty'))
SET.append(('GCN, pooled readout', main, 'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty'))
SET.append(('Laplacian-penalized Cox', main, 'lapcox_string', 'lapcox_shuffled', 'ridge'))
SET.append(('GAT', main, 'gat_string', 'gat_shuffled', 'gat_empty'))
if have_seeds:
    SET.append(('GAT, mean of three seeds', mean3, 'gat_string', 'gat_shuffled', 'gat_empty'))

rows = []
for label, W, x, sh, em in SET:
    for y, kind in [(sh, 'shuffled'), (em, 'empty')]:
        if len(W) and x in W and y in W:
            d = (W[x] - W[y]).dropna()
            if len(d) == 25:
                m, lo, hi, p = corrected_t(d, 332, 83)
                se = (hi - m) / stats.t.ppf(0.975, 24)
                rows.append({'setting': label, 'control': kind,
                             'primary': label in ('Main analysis (GCN, STRING)', 'GAT'), 'contrast': f'{x} - {y}', 'mean_x': W[x].mean(),
                             'mean_y': W[y].mean(), 'diff': m, 'lo': lo, 'hi': hi, 'p': p,
                             'mdd80': (stats.t.ppf(0.975, 24) + stats.t.ppf(0.8, 24)) * se})
R = pd.DataFrame(rows)
R.to_csv(OUT / 'robustness_contrasts.csv', index=False)
print(R.round(3).to_string(index=False))
if have_seeds:
    sd = pd.concat([s.mean() for s in seeds], axis=1)
    sd.columns = ['seed0', 'seed1000', 'seed2000']
    sd = sd.dropna()
    sd['range'] = sd.max(1) - sd.min(1)
    sd.to_csv(OUT / 'seed_means.csv')
