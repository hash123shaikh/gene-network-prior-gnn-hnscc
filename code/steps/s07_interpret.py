"""Step 7: interpretation on the development set only.

1. Integrated gradients (IG) for GCN with the STRING, shuffled and empty graphs (5 seeds each, mean |IG| per gene).
2. Overlap of the top-100 genes between graph variants (does the biological graph change what the model uses?).
3. Univariate Cox per gene (FDR) and lasso-selected genes as model-free / linear references.
4. Reactome enrichment (hypergeometric, BH-FDR) of each top-100 list; universe = the 2,000 modelled genes.
5. Leiden modules of the STRING graph on the modelled genes; module importance = mean |IG| (STRING model).
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import pandas as pd
import torch
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests
from hgg.data import load_processed, PROC, ROOT
from hgg.experiment import run_fit
from hgg.graphs import reactome_sets, string_edges, edge_index

OUT = ROOT / 'outputs' / 'interpret'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)
expr, clin = load_processed()
S = pd.read_csv(PROC / 'splits.csv')
dev = S[S.set == 'dev'].drop_duplicates('patient').patient.tolist()
SEEDS = [11, 22, 33, 44, 55]
TOP = 100


def ig_attr(model, X, steps=32):
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(lambda x: model(x))
    Xt = torch.tensor(X, dtype=torch.float32)
    A = []
    for i in range(0, len(Xt), 32):
        A.append(ig.attribute(Xt[i:i + 32], baselines=torch.zeros_like(Xt[i:i + 32]), n_steps=steps).detach().numpy())
    return np.abs(np.concatenate(A)).mean(0)


f_attr = OUT / 'ig_attributions.csv'
if f_attr.exists():
    ATTR = pd.read_csv(f_attr, index_col=0)
else:
    cols = {}
    for v in ['gcn_string', 'gcn_shuffled', 'gcn_empty']:
        acc = None
        for s in SEEDS:
            r = run_fit(v, expr, clin, dev, dev[:5], seed=s, return_model=True)
            a = ig_attr(r['model'], r['Xtr'])
            a = a / a.sum()
            acc = a if acc is None else acc + a
            genes = r['genes']
            print(v, s, 'done', flush=True)
        cols[v] = pd.Series(acc / len(SEEDS), index=genes)
    ATTR = pd.DataFrame(cols)
    ATTR.to_csv(f_attr)
genes = list(ATTR.index)

# univariate Cox per gene (development set)
f_uni = OUT / 'univariate_cox.csv'
if not f_uni.exists():
    from lifelines import CoxPHFitter
    rows = []
    X = expr.loc[dev, genes]
    X = (X - X.mean()) / X.std()
    for g in genes:
        d = pd.DataFrame({'t': clin.loc[dev, 'pfi_time'], 'e': clin.loc[dev, 'pfi'], 'x': X[g]})
        try:
            c = CoxPHFitter().fit(d, 't', 'e')
            rows.append({'gene': g, 'hr': float(np.exp(c.params_['x'])), 'p': float(c.summary.loc['x', 'p'])})
        except Exception:
            rows.append({'gene': g, 'hr': np.nan, 'p': np.nan})
    U = pd.DataFrame(rows).set_index('gene')
    U['fdr'] = multipletests(U.p.fillna(1), method='fdr_bh')[1]
    U.to_csv(f_uni)
U = pd.read_csv(f_uni, index_col=0)

# lasso genes on the full development set
r = run_fit('lasso_genes', expr, clin, dev, dev[:5], seed=11, return_model=True)
coef = pd.Series(r['model'].coef_[:, 0], index=r['genes'])
L = coef[coef != 0].sort_values(key=abs, ascending=False)
L.to_csv(OUT / 'lasso_genes.csv', header=['coef'])

lists = {v: list(ATTR[v].sort_values(ascending=False).index[:TOP]) for v in ATTR}
lists['univariate'] = list(U.sort_values('p').index[:TOP])
lists['lasso'] = list(L.index)
pd.DataFrame({k: pd.Series(v) for k, v in lists.items()}).to_csv(OUT / 'top_genes.csv', index=False)

# overlap
names = list(lists)
J = pd.DataFrame([[len(set(lists[a]) & set(lists[b])) for b in names] for a in names], index=names, columns=names)
J.to_csv(OUT / 'top_overlap_counts.csv')
rho = ATTR.corr(method='spearman')
rho.to_csv(OUT / 'attribution_spearman.csv')
print('top-100 overlap counts\n', J.to_string())
print('Spearman of attributions\n', rho.round(3).to_string())

# Reactome enrichment
sets = reactome_sets(10, 300)
uni = set(genes)
N = len(uni)
res = []
for name, gl in lists.items():
    q = set(gl) & uni
    for pw, gs in sets.items():
        K = len(gs & uni)
        if K < 5:
            continue
        k = len(gs & q)
        p = hypergeom.sf(k - 1, N, K, len(q)) if k > 0 else 1.0
        res.append({'list': name, 'pathway': pw, 'k': k, 'K': K, 'n': len(q), 'p': p})
E = pd.DataFrame(res)
E['fdr'] = E.groupby('list').p.transform(lambda p: multipletests(p, method='fdr_bh')[1])
E.sort_values(['list', 'p']).to_csv(OUT / 'reactome_enrichment.csv', index=False)
print(E[E.fdr < 0.05].groupby('list').size().rename('n_pathways_fdr05').to_string())
print(E.sort_values('p').groupby('list').head(3)[['list', 'pathway', 'k', 'K', 'p', 'fdr']].to_string(index=False))

# Leiden modules on STRING restricted to modelled genes
import igraph as ig
import leidenalg
ei = edge_index(string_edges(700), genes)
und = ei[:, ei[0] < ei[1]]
G = ig.Graph(n=len(genes), edges=und.T.tolist())
part = leidenalg.find_partition(G, leidenalg.ModularityVertexPartition, seed=2026)
mod = pd.Series(part.membership, index=genes, name='module')
MM = pd.DataFrame({'module': mod, 'ig_string': ATTR['gcn_string'], 'ig_shuffled': ATTR['gcn_shuffled']})
MS = MM.groupby('module').agg(size=('ig_string', 'size'), ig_string=('ig_string', 'mean'), ig_shuffled=('ig_shuffled', 'mean'))
MS = MS[MS['size'] >= 10].sort_values('ig_string', ascending=False)
# label each module by its most enriched Reactome pathway
lab = []
for m in MS.index:
    q = set(mod[mod == m].index)
    best = min(((hypergeom.sf(len(gs & q) - 1, N, len(gs & uni), len(q)), pw) for pw, gs in sets.items()
                if len(gs & uni) >= 5 and len(gs & q) > 0), default=(1, ''))
    lab.append(best[1])
MS['top_pathway'] = lab
MS.to_csv(OUT / 'leiden_modules.csv')
mod.to_csv(OUT / 'gene_modules.csv')
print(MS.head(10).to_string())

# 6. Do attributions follow graph topology? degree vs IG, IG vs univariate prognostic strength
from scipy.stats import spearmanr
deg = np.bincount(ei[0], minlength=len(genes))
pd.DataFrame({'degree': deg}, index=genes).to_csv(OUT / 'gene_degree.csv')
Ug = U.loc[genes]
rows = []
for c in ATTR:
    rows.append({'model': c, 'rho_degree': spearmanr(ATTR[c], deg)[0],
                 'rho_univariate': spearmanr(ATTR[c], -np.log10(Ug.p))[0]})
Q = pd.DataFrame(rows)
Q.to_csv(OUT / 'attribution_vs_degree.csv', index=False)
iso = deg == 0
ov_iso = len(set(lists['gcn_string']) & set(lists['gcn_shuffled']) & set(np.array(genes)[iso]))
print(Q.round(3).to_string(index=False))
print(f'isolated genes {iso.sum()}; shared top-100 genes that are isolated: {ov_iso} of '
      f'{len(set(lists["gcn_string"]) & set(lists["gcn_shuffled"]))}; univariate FDR<0.05: {(Ug.fdr < 0.05).sum()}')
