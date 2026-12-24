"""Step 12 (revision 1): attribution analysis extended to GAT and to a normalisation ablation (SAGE-style
separate self weight), with within-network seed stability as the reference for between-network agreement.

For each variant and seed: train on the full development set, integrated gradients (baseline = all-zero input,
i.e. the training mean after standardisation) on every development patient, mean |IG| per gene, normalised to sum 1.
"""
import os
import sys
from itertools import combinations
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from hgg.data import load_processed, PROC, ROOT
from hgg.experiment import run_fit
from hgg.graphs import string_edges, edge_index

OUT = ROOT / 'outputs' / 'interpret_rev1'
(OUT / 'seeds').mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
expr, clin = load_processed()
S = pd.read_csv(PROC / 'splits.csv')
dev = S[S.set == 'dev'].drop_duplicates('patient').patient.tolist()
VARIANTS = {'gcn_string': 5, 'gcn_shuffled': 5, 'gcn_empty': 5, 'sage_string': 5, 'sage_shuffled': 5, 'sage_empty': 5,
            'gat_string': 3, 'gat_shuffled': 3}
SEEDS = [11, 22, 33, 44, 55]
STEPS = {'gat': 16}


def ig(model, X, steps):
    from captum.attr import IntegratedGradients
    f = IntegratedGradients(lambda x: model(x))
    Xt = torch.tensor(X, dtype=torch.float32)
    out = []
    bs = 8 if steps <= 16 else 32
    for i in range(0, len(Xt), bs):
        out.append(f.attribute(Xt[i:i + bs], baselines=torch.zeros_like(Xt[i:i + bs]), n_steps=steps,
                               internal_batch_size=bs * steps).detach().numpy())
    a = np.abs(np.concatenate(out)).mean(0)
    return a / a.sum()


genes = None
for v, ns in VARIANTS.items():
    for s in SEEDS[:ns]:
        fn = OUT / 'seeds' / f'{v}_s{s}.npy'
        if fn.exists():
            continue
        r = run_fit(v, expr, clin, dev, dev[:5], seed=s, return_model=True)
        np.save(fn, ig(r['model'], r['Xtr'], STEPS.get(v.split('_')[0], 32)))
        pd.Series(r['genes']).to_csv(OUT / 'genes.csv', index=False)
        print(v, s, 'done', flush=True)
genes = pd.read_csv(OUT / 'genes.csv').iloc[:, 0].tolist()
A = {v: [np.load(OUT / 'seeds' / f'{v}_s{s}.npy') for s in SEEDS[:ns]] for v, ns in VARIANTS.items()}
M = pd.DataFrame({v: np.mean(a, 0) for v, a in A.items()}, index=genes)
M.to_csv(OUT / 'mean_attributions.csv')

deg = np.bincount(edge_index(string_edges(700), genes)[0], minlength=len(genes))
U = pd.read_csv(ROOT / 'outputs' / 'interpret' / 'univariate_cox.csv', index_col=0).reindex(genes)
logp = -np.log10(U.p.fillna(1).to_numpy())


def top(a, k=100):
    return set(np.argsort(-a)[:k])


rows = []
for v, a in A.items():
    within_rho = [spearmanr(x, y)[0] for x, y in combinations(a, 2)]
    within_ov = [len(top(x) & top(y)) for x, y in combinations(a, 2)]
    rows.append({'variant': v, 'n_seeds': len(a), 'rho_degree': spearmanr(M[v], deg)[0],
                 'rho_univariate': spearmanr(M[v], logp)[0],
                 'within_seed_rho': np.mean(within_rho), 'within_seed_top100': np.mean(within_ov),
                 'top100_isolated': int(sum(deg[i] == 0 for i in top(M[v].to_numpy())))})
Q = pd.DataFrame(rows)
Q.to_csv(OUT / 'attribution_summary.csv', index=False)
print(Q.round(3).to_string(index=False))

pairs = []
for fam in ('gcn', 'sage', 'gat'):
    x, y = f'{fam}_string', f'{fam}_shuffled'
    # between-network agreement computed seed-by-seed (same number of pairs as the within comparison)
    b_rho = [spearmanr(p, q)[0] for p in A[x] for q in A[y]]
    b_ov = [len(top(p) & top(q)) for p in A[x] for q in A[y]]
    pairs.append({'family': fam, 'between_rho_string_shuffled': np.mean(b_rho), 'between_top100': np.mean(b_ov),
                  'mean_attr_rho': spearmanr(M[x], M[y])[0],
                  'shared_top100_isolated': int(sum(deg[i] == 0 for i in top(M[x].to_numpy()) & top(M[y].to_numpy()))),
                  'shared_top100': len(top(M[x].to_numpy()) & top(M[y].to_numpy()))})
P = pd.DataFrame(pairs)
P.to_csv(OUT / 'between_network.csv', index=False)
print(P.round(3).to_string(index=False))
