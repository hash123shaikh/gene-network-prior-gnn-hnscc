"""Step 9: supplementary tables (LaTeX rows) from the saved outputs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from hgg.data import ROOT

O = ROOT / 'outputs'
TAB = ROOT / 'results' / 'tables'
TAB.mkdir(parents=True, exist_ok=True)
LAB = {'gcn_string': 'GCN, STRING', 'gcn_shuffled': 'GCN, shuffled', 'gcn_empty': 'GCN, no network', 'gcn_reactome': 'GCN, Reactome',
       'gat_string': 'GAT, STRING', 'gat_shuffled': 'GAT, shuffled', 'gat_empty': 'GAT, no network', 'mlp': 'Dense neural network',
       'gcn_reactomeshuffled': 'GCN, shuffled Reactome', 'sage_string': 'SAGE, STRING', 'sage_shuffled': 'SAGE, shuffled',
       'sage_empty': 'SAGE, no network', 'gcn_stringexp': 'GCN, STRING exp./db.', 'gcn_stringexpshuffled': 'GCN, shuffled exp./db.',
       'gcnpool_string': 'GCN pooled, STRING', 'gcnpool_shuffled': 'GCN pooled, shuffled', 'gcnpool_empty': 'GCN pooled, no network',
       'lapcox_string': 'Laplacian Cox, STRING', 'lapcox_shuffled': 'Laplacian Cox, shuffled', 'ridge': 'Ridge Cox',
       'clin_cox_path': 'Clinical + pathologic Cox', 'eplasso_string': 'Edge-product LASSO, STRING',
       'eplasso_shuffled': 'Edge-product LASSO, shuffled', 'lasso_genes': 'Cox-LASSO (genes)'}


def p(x):
    return '<0.001' if x < 0.001 else f'{x:.3f}' if x < 0.1 else f'{x:.2f}'


def esc(s):
    return str(s).replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('≥', '$\\geq$')


# S1 robustness
R = pd.read_csv(O / 'robustness' / 'robustness_contrasts.csv')
with open(TAB / 'tableS1.tex', 'w') as f:
    for _, r in R.iterrows():
        x, y = r.contrast.split(' - ')
        f.write(f'{esc(r.setting)} & {LAB[x]} vs {LAB[y]} & {r.mean_x:.3f} & {r.mean_y:.3f} & '
                f'{r["diff"]:+.3f} ({r.lo:+.3f} to {r.hi:+.3f}) & {p(r.p)} & {r.mdd80:.3f} \\\\\n')

# S2 seeds
fs = O / 'robustness' / 'seed_means.csv'
if fs.exists():
    S = pd.read_csv(fs, index_col=0)
    with open(TAB / 'tableS2.tex', 'w') as f:
        for m, r in S.iterrows():
            if m in LAB:
                f.write(f'{LAB[m]} & {r.seed0:.3f} & {r.seed1000:.3f} & {r.seed2000:.3f} & {r["range"]:.3f} \\\\\n')

# S3 top-15 genes per list
T = pd.read_csv(O / 'interpret' / 'top_genes.csv')
deg = pd.read_csv(O / 'interpret' / 'gene_degree.csv', index_col=0).degree
with open(TAB / 'tableS3.tex', 'w') as f:
    for i in range(15):
        cells = []
        for c in ['gcn_string', 'gcn_shuffled', 'gcn_empty', 'univariate', 'lasso']:
            g = T[c].iloc[i] if i < T[c].notna().sum() else ''
            cells.append(f'{g} ({int(deg.get(g, 0))})' if g else '')
        f.write(f'{i + 1} & ' + ' & '.join(cells) + ' \\\\\n')

# S4 top-3 Reactome pathways per list
E = pd.read_csv(O / 'interpret' / 'reactome_enrichment.csv')
with open(TAB / 'tableS4.tex', 'w') as f:
    names = {'gcn_string': 'GCN, STRING', 'gcn_shuffled': 'GCN, shuffled', 'gcn_empty': 'GCN, no network',
             'univariate': 'Univariate Cox', 'lasso': 'Cox-LASSO'}
    for c, nm in names.items():
        for _, r in E[E.list == c].sort_values('p').head(3).iterrows():
            f.write(f'{nm} & {esc(r.pathway)} & {int(r.k)}/{int(r.K)} & {p(r.p)} & {r.fdr:.2f} \\\\\n')

# S5 Leiden modules: attribution share among linked genes, STRING vs five rewirings (s13)
M = pd.read_csv(O / 'interpret_rev1' / 'module_shares.csv')
L = pd.read_csv(O / 'interpret' / 'leiden_modules.csv').set_index('module')
with open(TAB / 'tableS5.tex', 'w') as f:
    for _, r in M.iterrows():
        tp = L.top_pathway.get(int(r.module), '')
        f.write(f'{int(r.module)} & {int(r.n_linked_genes)} & {100 * r.share_string:.1f} & {100 * r.share_shuffled:.1f} & '
                f'{r.ratio:.2f} ({r.ratio_lo:.2f}--{r.ratio_hi:.2f}) & {p(r.p)} & {r.fdr:.2f} & {esc(tp) if isinstance(tp, str) and tp else "--"} \\\\\n')

# S8 positive control: absolute C-index (mean, SD over five simulations) per network, with oracle
rows8 = []
A1 = pd.read_csv(O / 'positive_control' / 'positive_control_runs.csv')
for (sig, b), D in A1.groupby(['signal', 'beta']):
    rows8.append((f'{sig} mean, $\\beta$={b}', D))
A2 = pd.read_csv(O / 'positive_control' / 'noisy' / 'runs.csv')
for (sig, sg), D in A2.groupby(['signal', 'sigma']):
    rows8.append((f'noisy {sig}, $\\sigma$={sg:g}', D))
PI = O / 'positive_control' / 'interaction' / 'runs.csv'
if PI.exists():
    IR = pd.read_csv(PI)
    for b in sorted(IR.beta.unique()):
        for fam, nm, ctl in [('gcn', 'GCN', 'gcn_empty'), ('gcnpool', 'GCN pooled', 'gcnpool_empty'), ('lapcox', 'Laplacian Cox', 'ridge')]:
            D = IR[IR.beta == b]
            D = D[D.model.isin(['oracle', f'{fam}_string', f'{fam}_shuffled', ctl])].copy()
            D['graph'] = D.model.map({'oracle': 'oracle', f'{fam}_string': 'string', f'{fam}_shuffled': 'shuffled', ctl: 'empty'})
            rows8.append((f'products, $\\beta$={b:g}, {nm}', D))
PD = O / 'positive_control' / 'decorrelated' / 'runs.csv'
if PD.exists():
    DR = pd.read_csv(PD)
    for b in sorted(DR.beta.unique()):
        for fam, nm, ctl in [('gcn', 'GCN', 'gcn_empty'), ('gcnpool', 'GCN pooled', 'gcnpool_empty'), ('sage', 'SAGE', 'sage_empty'),
                             ('gat', 'GAT', 'gat_empty'), ('lapcox', 'Laplacian Cox', 'ridge')]:
            D = DR[DR.beta == b]
            D = D[D.model.isin(['oracle', f'{fam}_string', f'{fam}_shuffled', ctl])].copy()
            D['graph'] = D.model.map({'oracle': 'oracle', f'{fam}_string': 'string', f'{fam}_shuffled': 'shuffled', ctl: 'empty'})
            rows8.append((f'independent edge products, $\\beta$={b:g}, {nm}', D))
PL = O / 'positive_control' / 'laplacian_smooth' / 'runs.csv'
if PL.exists():
    LR = pd.read_csv(PL)
    for case in LR.case.unique():
        D = LR[LR.case == case].copy()
        D['graph'] = D.model.map({'lapcox_string': 'string', 'lapcox_shuffled': 'shuffled', 'ridge': 'empty'})
        lab_ = case.replace('mean', 'module mean, $\\beta$=').replace('noisy', 'noisy module, $\\sigma$=') + ', Laplacian Cox'
        rows8.append((lab_, D))
with open(TAB / 'tableS8.tex', 'w') as f:
    for lab, D in rows8:
        cells = []
        for g in ('oracle', 'string', 'shuffled', 'empty'):
            v = D[D.graph == g].cindex
            cells.append(f'{v.mean():.3f} ({v.std():.3f})' if len(v) else '--')
        W = D.pivot_table(index='sim', columns='graph', values='cindex')
        dd = W['string'] - W['shuffled']
        f.write(f'{lab} & ' + ' & '.join(cells) + f' & {dd.mean():+.3f} ({int((dd > 0).sum())}/{len(dd)}) \\\\\n')
print('supplementary tables written')

# S6 exploratory CV contrasts (not primary)
C = pd.read_csv(O / 'cv' / 'main' / 'contrasts.csv')
LAB2 = dict(LAB, lasso_genes='Cox-LASSO (genes)', clin_cox='Clinical Cox', lasso_clin_genes='Cox-LASSO (clinical + genes)',
            rsf='Random survival forest')
with open(TAB / 'tableS6.tex', 'w') as f:
    for _, r in C[~C.primary].iterrows():
        x, y = r.contrast.split(' - ')
        f.write(f'{LAB2[x]} vs {LAB2[y]} & {r["diff"]:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}) & {p(r.p)} \\\\\n')

# S7 graph statistics per network (recomputed from each fold's gene selection; median over 25 folds)
import numpy as np
from hgg.data import load_processed, PROC
from hgg.train import select_genes
from hgg.experiment import select_connected
from hgg.graphs import string_edges, string_exp_edges, reactome_edges, edge_index, graph_stats
expr, clin = load_processed()
Sp = pd.read_csv(PROC / 'splits.csv')
dv = Sp[Sp.set == 'dev']
se = string_edges(700)
linked = (set(se.a) | set(se.b)) & set(expr.columns)
NET = [('STRING $\\geq$700 (main)', lambda g: edge_index(string_edges(700), g), False),
       ('STRING $\\geq$400', lambda g: edge_index(string_edges(400), g), False),
       ('STRING $\\geq$900', lambda g: edge_index(string_edges(900), g), False),
       ('STRING exp./db. $\\geq$400', lambda g: edge_index(string_exp_edges(400), g), False),
       ('Reactome co-membership', lambda g: edge_index(reactome_edges(g), g), False),
       ('STRING $\\geq$700, connected genes only', lambda g: edge_index(string_edges(700), g), True)]
S7rows = []
with open(TAB / 'tableS7.tex', 'w') as f:
    for lab, fn, conn in NET:
        st = []
        for r in range(5):
            for k in range(5):
                tr = dv[(dv.repeat == r) & (dv.fold != k)].patient.tolist()
                g = list(select_connected(expr.loc[tr], se, 2000)) if conn else list(select_genes(expr.loc[tr], 2000))
                st.append(graph_stats(fn(g), len(g)))
        D = pd.DataFrame(st).median()
        S7rows.append({'network': lab, **D.to_dict()})
        f.write(f'{lab} & {int(D.n_edges):,} & {D.mean_degree:.1f} & {int(D.max_degree)} & {int(D.isolated):,} \\\\\n')
pd.DataFrame(S7rows).to_csv(O / 'robustness' / 'network_stats.csv', index=False)
print('S6, S7 written')

# S10 scaling positive control (pan-cancer expression)
PS = O / 'positive_control' / 'scale' / 'runs.csv'
if PS.exists():
    SR = pd.read_csv(PS)
    MR = pd.read_csv(O / 'positive_control' / 'scale' / 'mlp_reference.csv') if (O / 'positive_control' / 'scale' / 'mlp_reference.csv').exists() else None
    names = {'gcn_string': 'GCN, STRING', 'gcn_shuffled': 'GCN, shuffled', 'gcn_empty': 'GCN, no network',
             'gcnpool_string': 'GCN pooled, STRING', 'gcnpool_shuffled': 'GCN pooled, shuffled', 'gcnpool_empty': 'GCN pooled, no network',
             'sage_string': 'SAGE, STRING', 'sage_shuffled': 'SAGE, shuffled', 'sage_empty': 'SAGE, no network', 'ridge': 'Ridge Cox'}
    P_ = SR[SR.model != 'oracle'].pivot_table(index='model', columns='n_train', values='cindex')
    with open(TAB / 'tableS10.tex', 'w') as f:
        for m, lab in names.items():
            f.write(lab + ' & ' + ' & '.join(f'{P_.loc[m, n]:.3f}' for n in P_.columns) + ' \\\\\n')
        if MR is not None:
            for inp, lab in [('all 2,000 genes', 'Dense network, all 2,000 genes'), ('module genes', 'Dense network, the 30 module genes only')]:
                g = MR[MR.input == inp].groupby('n_train').cindex.mean()
                f.write(lab + ' & ' + ' & '.join(f'{g[n]:.3f}' if n in g.index else '--' for n in P_.columns) + ' \\\\\n')
        f.write(f'Oracle & \\multicolumn{{{len(P_.columns)}}}{{l}}{{{SR[SR.model == "oracle"].cindex.mean():.3f}}} \\\\\n')
    print('S10 written')

# S11 diagnostics of the decorrelated edge-product control (pan-cancer; s15) and edge-product LASSO at HNSC size (s11f)
PG = O / 'positive_control' / 'scale' / 'diagnostics' / 'runs.csv'
if PG.exists():
    GR = pd.read_csv(PG).groupby(['model', 'n_train'])[['cindex', 'train_cindex']].mean()
    nm = {'edgeprod_lasso_string': 'Edge-product Cox-LASSO, STRING edges', 'edgeprod_lasso_shuffled': 'Edge-product Cox-LASSO, shuffled edges',
          'gcn_string': 'GCN, STRING', 'gcn_moduleonly': 'GCN, oracle module graph', 'gcnpool_string': 'GCN pooled, STRING',
          'gcnpool_moduleonly': 'GCN pooled, oracle module graph', 'sage_string': 'SAGE, STRING', 'sage_moduleonly': 'SAGE, oracle module graph',
          'mlp_all_mainreg': 'Dense network, all genes (main regularization)', 'mlp_module_mainreg': 'Dense network, module genes (main regularization)'}
    def tc(m, n):
        v = GR.loc[(m, n), 'train_cindex']
        return '--' if pd.isna(v) else f'{v:.3f}'
    with open(TAB / 'tableS11.tex', 'w') as f:
        for m, lab in nm.items():
            f.write(f'{lab} & {GR.loc[(m, 1000), "cindex"]:.3f} & {tc(m, 1000)} & {GR.loc[(m, 6000), "cindex"]:.3f} & {tc(m, 6000)} \\\\\n')
    print('S11 written')

# S12 GNNs on the 30 module genes only (s16)
PM = O / 'positive_control' / 'scale' / 'module_only' / 'runs.csv'
if PM.exists():
    MO = pd.read_csv(PM).groupby(['model', 'cfg', 'n_train']).cindex.mean()
    fam = {'gcn': 'GCN', 'gcnpool': 'GCN pooled', 'sage': 'SAGE', 'gat': 'GAT'}
    gname = {'string': 'STRING module edges', 'shuffled': 'shuffled', 'empty': 'no edges'}
    with open(TAB / 'tableS12.tex', 'w') as f:
        for k, kl in fam.items():
            for g, gl in gname.items():
                m = f'{k}_{g}'
                NS = sorted({n for (_, _, n) in MO.index})
                f.write(f'{kl}, {gl} & ' + ' & '.join(f'{MO.loc[(m, c, n)]:.3f}' for c in ('main', 'light') for n in NS) + ' \\\\\n')
    print('S12 written')

# S14 graph swap at prediction time (real data, test set; single-seed models)
GS = O / 'graph_swap' / 'graph_swap.csv'
if GS.exists():
    GS2 = O / 'graph_swap' / 'graph_swap_rev11.csv'
    G = pd.concat([pd.read_csv(GS)] + ([pd.read_csv(GS2)] if GS2.exists() else []))
    with open(TAB / 'tableS14.tex', 'w') as f:
        for k, nm in [(k, n) for k, n in (('gcn', 'GCN'), ('sage', 'SAGE'), ('gcnpool', 'GCN pooled'), ('gat', 'GAT'))
                      if k in set(G.model)]:
            g = G[G.model == k]
            f.write(f'{nm} & {g.c_string.mean():.3f} ({g.c_string.std():.3f}) & {g.c_shuffled.mean():.3f} ({g.c_shuffled.std():.3f}) & '
                    f'{g.c_none.mean():.3f} ({g.c_none.std():.3f}) & {g.rho_shuffled.mean():.2f} & {g.rho_none.mean():.2f} \\\\\n')
    print('S14 written')
# S10 add light-regularisation rows (s17a); S8 add edge-product at HNSC size (s11f)
LF = O / 'positive_control' / 'scale' / 'light_full' / 'runs.csv'
if LF.exists():
    LFd = pd.read_csv(LF).pivot_table(index='model', columns='n_train', values='cindex')
    nmL = {'gcn_string': 'GCN, STRING', 'gcn_shuffled': 'GCN, shuffled', 'gcn_empty': 'GCN, no network', 'sage_string': 'SAGE, STRING',
           'sage_shuffled': 'SAGE, shuffled', 'sage_empty': 'SAGE, no network', 'gcnpool_string': 'GCN pooled, STRING',
           'gcnpool_shuffled': 'GCN pooled, shuffled', 'gcnpool_empty': 'GCN pooled, no network'}
    with open(TAB / 'tableS10.tex', 'a') as f:
        f.write('\\midrule\n\\multicolumn{5}{@{}l}{\\textit{Light regularization}}\\\\\n')
        for m, lab in nmL.items():
            f.write(f'{lab} & -- & {LFd.loc[m, 1000]:.3f} & -- & {LFd.loc[m, 6000]:.3f} \\\\\n')
PE = O / 'positive_control' / 'decorrelated' / 'edgeprod_runs.csv'
if PE.exists():
    ER = pd.read_csv(PE)
    DR = pd.read_csv(O / 'positive_control' / 'decorrelated' / 'runs.csv')
    with open(TAB / 'tableS8.tex', 'a') as f:
        for b in sorted(ER.beta.unique()):
            E_ = ER[ER.beta == b].pivot_table(index='sim', columns='model', values='cindex')
            orc = DR[(DR.beta == b) & (DR.model == 'oracle')].cindex
            d = E_['eplasso_string'] - E_['eplasso_shuffled']
            f.write(f'independent edge products, $\\beta$={b:g}, edge-product LASSO & {orc.mean():.3f} ({orc.std():.3f}) & '
                    f'{E_["eplasso_string"].mean():.3f} ({E_["eplasso_string"].std():.3f}) & {E_["eplasso_shuffled"].mean():.3f} ({E_["eplasso_shuffled"].std():.3f}) & -- & '
                    f'{d.mean():+.3f} ({int((d > 0).sum())}/{len(d)}) \\\\\n')
    print('S8 edge-product rows added')
