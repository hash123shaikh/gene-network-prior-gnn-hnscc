"""Step 13 (revision 2): is module-level attribution under STRING different from that under rewired networks?

Leiden modules (s07) on the modelled genes. Attributions per seed (s12): 5 GCN runs on STRING, 5 on independent
rewirings. Within each run, attributions are renormalised over genes with at least one STRING link (so a model's
emphasis on isolated genes does not shift module shares), and the module share is the sum over its genes.
STRING vs shuffled per module: two-sided Mann-Whitney test, Benjamini-Hochberg over modules.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from hgg.data import ROOT

O = ROOT / 'outputs'
genes = pd.read_csv(O / 'interpret_rev1' / 'genes.csv').iloc[:, 0].tolist()
mod = pd.read_csv(O / 'interpret' / 'gene_modules.csv', index_col=0).iloc[:, 0].reindex(genes)
deg = pd.read_csv(O / 'interpret' / 'gene_degree.csv', index_col=0).degree.reindex(genes).to_numpy()
linked = deg > 0
runs = {g: [np.load(O / 'interpret_rev1' / 'seeds' / f'gcn_{g}_s{s}.npy') for s in (11, 22, 33, 44, 55)]
        for g in ('string', 'shuffled')}
sizes = mod.value_counts()
rows = []
for m in sizes[sizes >= 10].index:
    idx = (mod.to_numpy() == m) & linked
    sh = {g: [a[idx].sum() / a[linked].sum() for a in runs[g]] for g in runs}
    p = mannwhitneyu(sh['string'], sh['shuffled']).pvalue
    rows.append({'module': int(m), 'n_linked_genes': int(idx.sum()), 'share_string': np.mean(sh['string']),
                 'share_shuffled': np.mean(sh['shuffled']), 'ratio': np.mean(sh['string']) / np.mean(sh['shuffled']),
                 'p': p})
R = pd.DataFrame(rows)
R['fdr'] = multipletests(R.p, method='fdr_bh')[1]
R = R.sort_values('share_string', ascending=False)
R.to_csv(O / 'interpret_rev1' / 'module_shares.csv', index=False)
print(R.round(4).to_string(index=False))
print('modules with FDR<0.05:', int((R.fdr < 0.05).sum()), 'of', len(R), '| higher under STRING:', int((R.ratio > 1).sum()))

# Global test across modules (revision 3): statistic = sum over modules of |mean share STRING - mean share rewired| /
# pooled SD; exact permutation over all 252 ways of labelling 5 of the 10 runs as STRING.
from itertools import combinations
mods = list(sizes[sizes >= 10].index)
Sh = np.array([[a[(mod.to_numpy() == m) & linked].sum() / a[linked].sum() for m in mods]
               for a in runs['string'] + runs['shuffled']])           # 10 runs x modules


def stat(lab):
    x, y = Sh[lab], Sh[~lab]
    sd = np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / 2) + 1e-12
    return np.sum(np.abs(x.mean(0) - y.mean(0)) / sd)


obs_lab = np.array([True] * 5 + [False] * 5)
obs = stat(obs_lab)
perm = []
for c in combinations(range(10), 5):
    lab = np.zeros(10, bool)
    lab[list(c)] = True
    perm.append(stat(lab))
p_global = float(np.mean(np.array(perm) >= obs - 1e-12))
# effect sizes: ratio of mean shares with a bootstrap interval over runs
rng = np.random.default_rng(2026)
ci = []
for k in range(len(mods)):
    bs = [Sh[rng.integers(0, 5, 5), k].mean() / Sh[5 + rng.integers(0, 5, 5), k].mean() for _ in range(2000)]
    ci.append(np.percentile(bs, [2.5, 97.5]))
R2 = R.set_index('module').loc[[int(m) for m in mods]].copy()
R2['ratio_lo'], R2['ratio_hi'] = [c[0] for c in ci], [c[1] for c in ci]
R2.reset_index().sort_values('share_string', ascending=False).to_csv(O / 'interpret_rev1' / 'module_shares.csv', index=False)
pd.Series({'global_stat': obs, 'p_global_exact': p_global, 'n_perm': len(perm)}).to_csv(O / 'interpret_rev1' / 'module_global_test.csv', header=['value'])
print(f'global permutation test: statistic {obs:.2f}, exact p = {p_global:.3f} ({len(perm)} labellings)')
