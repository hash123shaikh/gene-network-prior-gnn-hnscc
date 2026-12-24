"""Step 23: export the key result tables as plain CSV (and Markdown for the README) into tables/.

Reads outputs/ and the LaTeX row files written by s08/s19 (results/tables by default; set TABDIR to override).
usage: python code/steps/s23_export_tables.py [OUT_DIR]
"""
import os
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / 'outputs'
TABDIR = Path(os.environ.get('TABDIR', ROOT / 'results' / 'tables'))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'tables'
OUT.mkdir(parents=True, exist_ok=True)

LABEL = {'clin_cox': 'Clinical Cox', 'clin_cox_path': 'Clinical + pathologic Cox', 'lasso_genes': 'Cox-LASSO, genes',
         'lasso_clin_genes': 'Cox-LASSO, clinical + genes', 'ridge': 'Ridge Cox, genes', 'rsf': 'Random survival forest',
         'mlp': 'Dense neural network', 'lapcox_string': 'Laplacian Cox, STRING', 'lapcox_shuffled': 'Laplacian Cox, shuffled',
         'eplasso_string': 'Edge-product Cox, STRING', 'eplasso_shuffled': 'Edge-product Cox, shuffled',
         'gcn_string': 'GCN, STRING', 'gcn_shuffled': 'GCN, shuffled', 'gcn_empty': 'GCN, no network',
         'gcn_reactome': 'GCN, Reactome', 'gcn_reactomeshuffled': 'GCN, shuffled Reactome', 'gat_string': 'GAT, STRING',
         'gat_shuffled': 'GAT, shuffled', 'gat_empty': 'GAT, no network', 'gcnpool_string': 'GCN pooled, STRING',
         'gcnpool_shuffled': 'GCN pooled, shuffled', 'gcnpool_empty': 'GCN pooled, no network',
         'sage_string': 'SAGE, STRING', 'sage_shuffled': 'SAGE, shuffled', 'sage_empty': 'SAGE, no network',
         'ridge_genes': 'Ridge Cox, genes', 'gcn_stringexp': 'GCN, STRING experimental/database',
         'gcn_stringexpshuffled': 'GCN, shuffled STRING experimental/database'}


def lab(c):
    a, b = c.split(' - ')
    return f'{LABEL.get(a, a)} vs {LABEL.get(b, b)}'


def detex(x):
    x = re.sub(r'\$([+\-])\$', r'\1', x)
    x = re.sub(r'\\textit\{([^}]*)\}', r'\1', x)
    x = x.replace('\\beta', 'β').replace('$', '').replace('--', '–').replace('\\ ', ' ').replace('\\', '')
    return re.sub(r'\s+', ' ', x).strip()


def write(df, name, md_cols=None):
    df.to_csv(OUT / f'{name}.csv', index=False)
    print('written', name, df.shape)
    return df


# 1. primary comparisons (cross-validation and held-out test)
cc = pd.read_csv(O / 'cv' / 'main' / 'contrasts.csv').drop_duplicates('contrast').set_index('contrast')
tc = pd.read_csv(O / 'test' / 'test_contrasts.csv').drop_duplicates('contrast').set_index('contrast')
rows = []
for c, r in cc.iterrows():
    t = tc.loc[c] if c in tc.index else None
    rows.append({'comparison': lab(c), 'primary': bool(r.primary), 'cv_difference': round(r['diff'], 4),
                 'cv_ci_low': round(r.ci_lo, 4), 'cv_ci_high': round(r.ci_hi, 4), 'cv_p': round(r.p, 4),
                 'min_detectable_difference_80pct': round(r.mdd80, 4),
                 'test_difference': None if t is None else round(t['diff'], 4),
                 'test_ci_low': None if t is None else round(t.lo, 4),
                 'test_ci_high': None if t is None else round(t.hi, 4),
                 'test_p_bootstrap': None if t is None else round(t.p_boot, 4)})
T1 = write(pd.DataFrame(rows).sort_values(['primary', 'comparison'], ascending=[False, True]), 'T1_network_comparisons')

# 2. performance of every model
cv = pd.read_csv(O / 'cv' / 'main' / 'fold_cindex.csv')
tm = pd.read_csv(O / 'test' / 'test_metrics.csv')
perf = cv.groupby('model').cindex.agg(cv_mean='mean', cv_sd='std').reset_index()
for metric in tm.metric.unique():
    m = tm[tm.metric == metric].set_index('model')
    perf[f'test_{metric}'] = perf.model.map(m.value)
perf['model'] = perf.model.map(lambda m: LABEL.get(m, m))
T2 = write(perf.sort_values('cv_mean', ascending=False).round(4), 'T2_model_performance')

# 3. sensitivity analyses (biological vs shuffled)
rb = pd.read_csv(O / 'robustness' / 'robustness_contrasts.csv')
rb = rb[rb.control == 'shuffled'][['setting', 'primary', 'diff', 'lo', 'hi', 'p', 'mdd80']]
T3 = write(rb.rename(columns={'diff': 'difference', 'lo': 'ci_low', 'hi': 'ci_high', 'mdd80': 'min_detectable_difference_80pct'})
           .sort_values('difference', ascending=False).round(4), 'T3_sensitivity_analyses')

# 4. boundary conditions (rows of the paper's boundary table, and every heatmap cell)
bt = TABDIR / 'table_boundary.tex'
if bt.exists():
    rows = []
    for ln in bt.read_text().splitlines():
        ln = ln.strip().rstrip('\\').strip()
        if ln.count('&') == 5:
            rows.append([detex(x) for x in ln.split('&')])
    T4 = write(pd.DataFrame(rows, columns=['signal', 'model_and_genes', 'n_train', 'gain_over_shuffled',
                                           'network_helped', 'why']), 'T4_boundary_conditions')
cells = pd.read_csv(O / 'boundary' / 'cells.csv').rename(columns={'col': 'training_set', 'gain': 'gain_over_shuffled',
                                                                 'frac': 'fraction_positive', 'nsim': 'n_simulations',
                                                                 'c_string': 'cindex_biological'})
write(cells.round(4), 'T5_boundary_map_cells')

# 5. cohort
coh = TABDIR / 'table1_cohort.csv'
if coh.exists():
    c6 = pd.read_csv(coh)
    c6 = c6.rename(columns={c6.columns[0]: 'characteristic'}).replace('--', '\u2013', regex=True)
    write(c6, 'T6_cohort')
