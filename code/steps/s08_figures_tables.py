"""Step 8: figures, tables and numbers.tex (every number quoted in the text comes from here)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hgg.figstyle import box_panels
from hgg.data import load_processed, PROC, ROOT
from hgg import metrics as M
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

O = ROOT / 'outputs'
FIG = ROOT / 'results' / 'figures'
TAB = ROOT / 'results' / 'tables'
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 6.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300})
TEAL, ORANGE, GREY, DARK = '#0F7C80', '#D9822B', '#9AA5AB', '#1F2A30'
LABEL = {'clin_cox': 'Clinical Cox', 'lasso_genes': 'Cox-LASSO (genes)', 'lasso_clin_genes': 'Cox-LASSO (clinical + genes)',
         'rsf': 'Random survival forest', 'mlp': 'Dense neural network', 'gcn_string': 'GCN, STRING graph',
         'gcn_shuffled': 'GCN, shuffled graph', 'gcn_empty': 'GCN, no graph', 'gcn_reactome': 'GCN, Reactome graph',
         'gat_string': 'GAT, STRING graph', 'gat_shuffled': 'GAT, shuffled graph', 'gat_empty': 'GAT, no graph',
         'gcn_reactomeshuffled': 'GCN, shuffled Reactome graph', 'sage_string': 'SAGE, STRING graph',
         'sage_shuffled': 'SAGE, shuffled graph', 'sage_empty': 'SAGE, no graph', 'gcn_stringexp': 'GCN, STRING (exp./db.)',
         'gcn_stringexpshuffled': 'GCN, shuffled STRING (exp./db.)', 'clin_cox_path': 'Clinical + pathologic Cox',
         'ridge': 'Ridge Cox (genes)', 'lapcox_string': 'Laplacian Cox, STRING', 'lapcox_shuffled': 'Laplacian Cox, shuffled',
         'gcnpool_string': 'GCN pooled, STRING graph', 'gcnpool_shuffled': 'GCN pooled, shuffled graph',
         'gcnpool_empty': 'GCN pooled, no graph', 'eplasso_string': 'Edge-product LASSO, STRING',
         'eplasso_shuffled': 'Edge-product LASSO, shuffled'}
ORDER = ['clin_cox', 'clin_cox_path', 'lasso_genes', 'lasso_clin_genes', 'ridge', 'rsf', 'mlp', 'lapcox_shuffled', 'lapcox_string',
         'eplasso_shuffled', 'eplasso_string',
         'gcn_empty', 'gcn_shuffled', 'gcn_string', 'gcn_reactome', 'gat_empty', 'gat_shuffled', 'gat_string',
         'gcnpool_empty', 'gcnpool_shuffled', 'gcnpool_string']
COL = {m: (TEAL if 'string' in m or ('reactome' in m and 'shuffled' not in m) else ORANGE if 'shuffled' in m else GREY)
       for m in ORDER + ['gcn_reactomeshuffled', 'sage_string', 'sage_shuffled', 'sage_empty']}
NUM = {}


def fmt(x, d=3):
    return f'{x:.{d}f}'


def pfmt(p):
    return '<0.001' if p < 0.001 else f'{p:.2f}' if p >= 0.1 else f'{p:.3f}'


expr, clin = load_processed()
S = pd.read_csv(PROC / 'splits.csv')
dev = S[S.set == 'dev'].drop_duplicates('patient').patient.tolist()
test = S[S.set == 'test'].patient.tolist()

# ---------------- Table 1: cohort ----------------
def describe(ids):
    c = clin.loc[ids]
    r = {'Patients': f'{len(c)}', 'PFI events': f'{int(c.pfi.sum())} ({100 * c.pfi.mean():.0f}%)',
         'Median observed follow-up, months (IQR)': '{:.1f} ({:.1f}--{:.1f})'.format(*(c.pfi_time.quantile([.5, .25, .75]) / 30.44)),
         'Age, years, median (IQR)': '{:.0f} ({:.0f}--{:.0f})'.format(*c.age.quantile([.5, .25, .75])),
         'Male sex': f'{int(c.male.sum())} ({100 * c.male.mean():.0f}%)'}
    for var, lab, levels in [('site', 'Primary site', ['oral_cavity', 'larynx', 'oropharynx', 'other']),
                             ('stage', 'Clinical stage', ['I-II', 'III', 'IV', 'unknown']),
                             ('hpv', 'HPV status', ['positive', 'negative', 'unknown']),
                             ('radiotherapy', 'Radiotherapy', ['yes', 'no', 'unknown']),
                             ('smoking', 'Smoking', ['ever', 'never', 'unknown'])]:
        for lv in levels:
            n = int((c[var] == lv).sum())
            r[f'{lab}: {lv.replace("_", " ")}'] = f'{n} ({100 * n / len(c):.0f}%)'
    return r


T1 = pd.DataFrame({'Development': describe(dev), 'Test': describe(test)})
T1.to_csv(TAB / 'table1_cohort.csv')
with open(TAB / 'table1.tex', 'w') as f:
    for k, row in T1.iterrows():
        f.write(f'{k} & {row.Development} & {row.Test} \\\\\n'.replace('%', '\\%'))

# ---------------- CV and test results ----------------
cv = pd.read_csv(O / 'cv' / 'main' / 'fold_cindex.csv')
cvs = cv.groupby('model').cindex.agg(['mean', 'std'])
tm = pd.read_csv(O / 'test' / 'test_metrics.csv')
tcon = pd.read_csv(O / 'test' / 'test_contrasts.csv')
ccon = pd.read_csv(O / 'cv' / 'main' / 'contrasts.csv')

# Kaplan-Meier (no-model) reference IBS on the test set, same administrative censoring as s05
t_tr, e_tr = clin.loc[dev, 'pfi_time'].to_numpy(float), clin.loc[dev, 'pfi'].to_numpy(int)
t_te, e_te = clin.loc[test, 'pfi_time'].to_numpy(float), clin.loc[test, 'pfi'].to_numpy(int)
ADMIN, TAU = 5 * 365.25, 3 * 365.25
tc, ec = np.minimum(t_te, ADMIN), np.where(t_te > ADMIN, 0, e_te)
grid = np.linspace(90, TAU, 30)
g = grid[(grid < tc.max()) & (grid > tc.min())]
from lifelines import KaplanMeierFitter
km = KaplanMeierFitter().fit(t_tr, e_tr)
skm = np.tile(km.survival_function_at_times(g).to_numpy(), (len(test), 1))
ibs_km = M.ibs(t_tr, e_tr, tc, ec, skm, g)
NUM['ibsKM'] = fmt(ibs_km)
_ibs = tm[(tm.metric == 'ibs') & tm.model.isin(ORDER)].set_index('model').value
NUM['ibsMin'] = fmt(_ibs.min())
NUM['ibsMax'] = fmt(_ibs.max())
_below = [m for m in _ibs.index if _ibs[m] < ibs_km]
NUM['nBelowKM'] = len(_below)
NUM['belowKM'] = '; '.join(LABEL[m].replace('GCN pooled', 'pooled GCN') for m in _below) if _below else 'none'
_cs = pd.read_csv(O / 'test' / 'calibration_slope.csv').set_index('model').slope
NUM['nCalBelowOne'] = int((_cs.reindex(ORDER).dropna() < 1).sum())
NUM['nCalModels'] = int(_cs.reindex(ORDER).notna().sum())
# selected penalties of the network-penalized Cox model in the 25 main folds
_lz = [np.load(f) for f in sorted((O / 'cv' / 'main' / 'lapcox_string').glob('*.npz'))]
_lap = np.array([float(z['lap']) for z in _lz if 'lap' in z])
_al = np.array([float(z['alpha']) for z in _lz if 'alpha' in z])
if _lap.size:
    NUM['lapNpos'] = int((_lap > 0).sum())
    from hgg.linear import C_GRID
    NUM['lapNmin'] = int((np.isclose(_lap, min(C_GRID))).sum())
    NUM['lapGridMin'] = f'{min(C_GRID):g}'
    NUM['lapGridMax'] = f'{max(C_GRID):g}'
    NUM['lapMax'] = f'{_lap.max():g}'
    NUM['lapMed'] = f'{np.median(_lap):g}'
    NUM['lapAlphaMed'] = f'{np.median(_al):g}'
    from collections import Counter
    NUM['lapMode'] = f'{Counter(_lap.tolist()).most_common(1)[0][0]:g}'

with open(TAB / 'table2.tex', 'w') as f:
    for m in ORDER:
        def cell(metric):
            r = tm[(tm.model == m) & (tm.metric == metric)].iloc[0]
            return f'{r.value:.3f} ({r.lo:.2f}--{r.hi:.2f})'
        _csd = pd.read_csv(O / 'test' / 'calibration_slope.csv').set_index('model')
        cs_ = f'{_csd.loc[m, "slope"]:.2f} ({_csd.loc[m, "lo"]:.2f}--{_csd.loc[m, "hi"]:.2f})' if m in _csd.index else '--'
        f.write(f'{LABEL[m]} & {cvs.loc[m, "mean"]:.3f} ({cvs.loc[m, "std"]:.3f}) & {cell("harrell")} & '
                f'{cell("uno")} & {cell("auc2y")} & {cell("ibs")} & {cs_} \\\\\n')
        if m in ('mlp', 'eplasso_string', 'gcn_reactome', 'gat_string'):
            f.write('\\colrule\n')

# contrasts table
PRIM = ['gcn_string - gcn_shuffled', 'gcn_string - gcn_empty', 'gat_string - gat_shuffled', 'gat_string - gat_empty',
        'gcn_reactome - gcn_shuffled', 'gcn_reactome - gcn_empty']
ADDED = ['gcn_reactome - gcn_reactomeshuffled', 'eplasso_string - eplasso_shuffled', 'lapcox_string - lapcox_shuffled', 'lapcox_string - ridge', 'gcnpool_string - gcnpool_shuffled', 'gcnpool_string - gcnpool_empty']
with open(TAB / 'table3.tex', 'w') as f:
    for k in PRIM + ['__sep__'] + ADDED:
        if k == '__sep__':
            f.write('\\colrule\n\\multicolumn{6}{@{}l}{\\textit{Added after review}}\\\\\n')
            continue
        r = ccon[ccon.contrast == k].iloc[0]
        x, y = k.split(' - ')
        t = tcon[tcon.contrast == k]
        tt = (f'{t.iloc[0]["diff"]:+.3f} ({t.iloc[0].lo:+.3f} to {t.iloc[0].hi:+.3f}) & {pfmt(t.iloc[0].p_boot)}'
              if len(t) else 'n.e. & --')
        yl = LABEL[y].split(', ')[1] if ', ' in LABEL[y] else LABEL[y]
        f.write(f'{LABEL[x]} vs {yl} & {r["diff"]:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}) & '
                f'{pfmt(r.p)} & {r.mdd80:.3f} & {tt} \\\\\n')

# ---------------- Figure 2: CV distribution + test point ----------------
fig, ax = plt.subplots(figsize=(5.0, 3.0))
for i, m in enumerate(ORDER):
    v = cv[cv.model == m].cindex.to_numpy()
    ax.boxplot(v, positions=[i], widths=0.55, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor=COL[m], alpha=0.35, edgecolor=COL[m]), medianprops=dict(color=DARK),
               whiskerprops=dict(color=COL[m]), capprops=dict(color=COL[m]))
    ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), v, s=5, color=COL[m], alpha=0.7, lw=0)
    tv = tm[(tm.model == m) & (tm.metric == 'harrell')].value.iloc[0]
    ax.scatter([i], [tv], marker='D', s=22, color=DARK, zorder=5)
ax.axhline(0.5, color=GREY, lw=0.6, ls=':')
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels([LABEL[m] for m in ORDER], rotation=40, ha='right')
ax.set_ylabel('Harrell C-index')
ax.scatter([], [], marker='D', s=22, color=DARK, label='Held-out test set')
ax.legend(frameon=False, loc='upper left')
box_panels(fig)
fig.savefig(FIG / 'fig2_performance.pdf')
fig.savefig(FIG / 'fig2_performance.png')
plt.close(fig)

# ---------------- Figure 3: forest of graph contrasts (CV and test) + robustness ----------------
rob = pd.read_csv(O / 'robustness' / 'robustness_contrasts.csv') if (O / 'robustness' / 'robustness_contrasts.csv').exists() else None
fig, axes = plt.subplots(1, 2, figsize=(5.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1]))
ax = axes[0]
keys = PRIM
names = ['GCN: STRING vs shuffled', 'GCN: STRING vs none', 'GAT: STRING vs shuffled', 'GAT: STRING vs none',
         'GCN: Reactome vs shuffled STRING', 'GCN: Reactome vs none']
for i, (k, nme) in enumerate(zip(keys, names)):
    y = len(keys) - i
    r = ccon[ccon.contrast == k].iloc[0]
    ax.errorbar(r['diff'], y + 0.15, xerr=[[r['diff'] - r.ci_lo], [r.ci_hi - r['diff']]], fmt='o', color=TEAL, ms=4, capsize=2)
    t = tcon[tcon.contrast == k]
    if len(t):
        t = t.iloc[0]
        ax.errorbar(t['diff'], y - 0.15, xerr=[[t['diff'] - t.lo], [t.hi - t['diff']]], fmt='s', color=ORANGE, ms=4, capsize=2)
ax.axvline(0, color=DARK, lw=0.7)
ax.set_xticks([-0.05, 0.05])
ax.set_xticklabels(['\u22120.05', '0.05'])
ax.set_yticks(range(len(keys), 0, -1))
ax.set_yticklabels(names)
ax.set_xlabel('Difference\nin C-index')
ax.errorbar([], [], fmt='o', color=TEAL, label='Cross-validation (25 folds)')
ax.errorbar([], [], fmt='s', color=ORANGE, label='Held-out test set')
ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1.0, 1.0), fontsize=7)
ax.set_title('a', loc='left', fontweight='bold')
ax = axes[1]
if rob is not None:
    R = rob[(rob.control == 'shuffled') & ~rob.primary].reset_index(drop=True)
    for i, r in R.iterrows():
        y = len(R) - i
        ax.errorbar(r['diff'], y, xerr=[[r['diff'] - r.lo], [r.hi - r['diff']]], fmt='o', color=TEAL, ms=4, capsize=2)
    ax.set_yticks(range(len(R), 0, -1))
    ax.set_yticklabels([x.replace('Main analysis (GCN, STRING)', 'Main analysis').replace('experimental/database', 'exp./db.') for x in R.setting])
    ax.axvline(0, color=DARK, lw=0.7)
    ax.set_xticks([-0.05, 0.05])
    ax.set_xticklabels(['\u22120.05', '0.05'])
    ax.set_xlabel('Difference\nin C-index')
ax.set_title('b', loc='left', fontweight='bold')
box_panels(fig)
fig.savefig(FIG / 'fig3_contrasts.pdf')
fig.savefig(FIG / 'fig3_contrasts.png')
plt.close(fig)

# ---------------- Figure 4: attributions vs degree (revision 1: GCN, GCN no network, SAGE, GAT) ----------------
A = pd.read_csv(O / 'interpret_rev1' / 'mean_attributions.csv', index_col=0)
deg = pd.read_csv(O / 'interpret' / 'gene_degree.csv', index_col=0).degree.reindex(A.index)
Q2 = pd.read_csv(O / 'interpret_rev1' / 'attribution_summary.csv').set_index('variant')
fig, axes = plt.subplots(1, 4, figsize=(5.0, 1.75), sharey=False)
for ax, m, ttl in zip(axes, ['gcn_string', 'gcn_empty', 'sage_string', 'gat_string'],
                      ['GCN, STRING', 'GCN, no network', 'SAGE, STRING', 'GAT, STRING']):
    ax.scatter(deg + 1, A[m] * 1e3, s=2, color=COL.get(m, TEAL), alpha=0.5, lw=0)
    ax.set_xscale('log')
    ax.set_title(f'{ttl}\n$\\rho$ = {Q2.loc[m, "rho_degree"]:.2f}'.replace('-', '\u2212'), fontsize=6.5)
    ax.set_xlabel('Degree + 1')
axes[0].set_ylabel('Mean |IG| (×10$^{-3}$)')
box_panels(fig)
fig.savefig(FIG / 'fig4_attribution_degree.pdf')
fig.savefig(FIG / 'fig4_attribution_degree.png')
plt.close(fig)
Q = pd.read_csv(O / 'interpret' / 'attribution_vs_degree.csv').set_index('model')
BN = pd.read_csv(O / 'interpret_rev1' / 'between_network.csv').set_index('family')
for m in Q2.index:
    k = m.replace('_', '')
    NUM[f'rdeg{k}'] = f'{Q2.loc[m, "rho_degree"]:.2f}'.replace('-', '$-$')
    NUM[f'runi{k}'] = f'{Q2.loc[m, "rho_univariate"]:.2f}'.replace('-', '$-$')
    NUM[f'within{k}'] = f'{Q2.loc[m, "within_seed_rho"]:.2f}'
    NUM[f'isotop{k}'] = int(Q2.loc[m, 'top100_isolated'])
for fam in BN.index:
    NUM[f'between{fam}'] = f'{BN.loc[fam, "between_rho_string_shuffled"]:.2f}'

# ---------------- Figure 5: positive controls (+ empirical null if available) ----------------
PC = pd.read_csv(O / 'positive_control' / 'positive_control_runs.csv')
PN = pd.read_csv(O / 'positive_control' / 'noisy' / 'runs.csv')
def pcdiff(D, key, val, sig):
    W = D[D.signal == sig].pivot_table(index=[key, 'sim'], columns='graph', values='cindex').reset_index()
    W = W[W[key] == val]
    return (W['string'] - W['shuffled']).to_numpy(), (W['string'] - W['empty']).to_numpy()
nullf = O / 'null' / 'gcn' / 'null_runs.csv'
ncol = 2 if nullf.exists() else 1
fig, axes = plt.subplots(1, ncol, figsize=(5.0, 3.2), squeeze=False, gridspec_kw=dict(width_ratios=[1.5, 1][:ncol]))
ax = axes[0, 0]
cases = [('Module mean, $\\beta$=1', PC, 'beta', 1.0, 'module'), ('Scattered mean, $\\beta$=1', PC, 'beta', 1.0, 'scattered'),
         ('Noisy module, $\\sigma$=1', PN, 'sigma', 1.0, 'module'), ('Noisy module, $\\sigma$=2', PN, 'sigma', 2.0, 'module'),
         ('Noisy module, $\\sigma$=4', PN, 'sigma', 4.0, 'module')]
for i, (lab, D, key, val, sig) in enumerate(cases):
    sh, em = pcdiff(D, key, val, sig)
    if len(sh) == 0:
        continue
    y = len(cases) - i
    ax.scatter(sh, np.full(len(sh), y + 0.12), s=8, color=ORANGE, lw=0)
    ax.scatter(em, np.full(len(em), y - 0.12), s=8, color=GREY, lw=0)
    ax.plot([sh.mean()] * 2, [y + 0.02, y + 0.22], color=ORANGE, lw=1.5)
    ax.plot([em.mean()] * 2, [y - 0.22, y - 0.02], color=GREY, lw=1.5)
    k = lab.split(',')[0].replace(' ', '').replace('mean', 'Mean')
    tag = {0: 'pcModMean', 1: 'pcScatMean', 2: 'pcNoisyA', 3: 'pcNoisyB', 4: 'pcNoisyC'}[i]
    NUM[tag + 'Shuf'] = f'{sh.mean():+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM[tag + 'Empty'] = f'{em.mean():+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM[tag + 'Npos'] = int((sh > 0).sum())
PI = O / 'positive_control' / 'interaction' / 'runs.csv'
PD = O / 'positive_control' / 'decorrelated' / 'runs.csv'
extra = []
if PI.exists():
    IR = pd.read_csv(PI)
    WI = IR.pivot_table(index=['beta', 'sim'], columns='model', values='cindex')
    for fam in ('gcn', 'gcnpool', 'lapcox'):
        for b in (1.0, 2.0):
            sh = (WI[f'{fam}_string'] - WI[f'{fam}_shuffled']).xs(b).to_numpy()
            em = (WI[f'{fam}_string'] - WI['ridge' if fam == 'lapcox' else f'{fam}_empty']).xs(b).to_numpy()
            tg = {'gcn': 'Gcn', 'gcnpool': 'Pool', 'lapcox': 'Lap'}[fam] + ('A' if b == 1.0 else 'B')
            NUM[f'pcInt{tg}Shuf'] = f'{sh.mean():+.3f}'.replace('+', '$+$').replace('-', '$-$')
            NUM[f'pcInt{tg}Empty'] = f'{em.mean():+.3f}'.replace('+', '$+$').replace('-', '$-$')
            NUM[f'pcInt{tg}Npos'] = int((sh > 0).sum())
            NUM[f'pcInt{tg}N'] = len(sh)
    NUM['pcIntRidgeB'] = f'{IR[IR.model == "ridge"].groupby("beta").cindex.mean().loc[2.0]:.2f}'
    NUM['pcIntPoolEmptyB'] = f'{IR[IR.model == "gcnpool_empty"].groupby("beta").cindex.mean().loc[2.0]:.3f}'
    NUM['pcIntPoolB'] = f'{IR[IR.model == "gcnpool_string"].groupby("beta").cindex.mean().loc[2.0]:.3f}'
if PD.exists():
    DR = pd.read_csv(PD)
    WD = DR.pivot_table(index=['beta', 'sim'], columns='model', values='cindex')
    for fam, lab in [('gcn', 'GCN'), ('gcnpool', 'GCN pooled'), ('sage', 'SAGE'), ('gat', 'GAT'), ('lapcox', 'Laplacian Cox')]:
        sh = (WD[f'{fam}_string'] - WD[f'{fam}_shuffled']).xs(2.0).to_numpy()
        em = (WD[f'{fam}_string'] - WD['ridge' if fam == 'lapcox' else f'{fam}_empty']).xs(2.0).to_numpy()
        extra.append((f'Edge products, {lab}', sh, em))
    mc = DR[DR.model != 'oracle'].groupby(['model', 'beta']).cindex.mean()
    NUM['dcMin'] = f'{mc.min():.2f}'
    NUM['dcMax'] = f'{mc.max():.2f}'
    oc = DR[DR.model == 'oracle'].groupby('beta').cindex.mean()
    NUM['dcOracleA'] = f'{oc.loc[1.0]:.2f}'
    NUM['dcOracleB'] = f'{oc.loc[2.0]:.2f}'
    NUM['dcNsim'] = int(DR.sim.nunique())
PS = O / 'positive_control' / 'scale' / 'runs.csv'
if PS.exists():
    SR = pd.read_csv(PS)
    allm = SR[SR.model != 'oracle'].groupby(['model', 'n_train']).cindex.mean()   # every model, every training size
    NUM['scMin'] = f'{allm.min():.2f}'
    NUM['scMax'] = f'{allm.max():.2f}'
    NUM['scOracle'] = f'{SR[SR.model == "oracle"].cindex.mean():.2f}'
    NUM['scNmax'] = f'{int(SR.n_train.max()):,}'
    WS = SR[SR.model != 'oracle'].pivot_table(index=['n_train', 'sim'], columns='model', values='cindex')
    dmax = max(float((WS[f'{f}_string'] - WS[f'{f}_shuffled']).groupby(level=0).mean().abs().max())
               for f in ('gcn', 'gcnpool', 'sage'))   # largest |mean difference| over families and sizes
    NUM['scMaxAbsDiff'] = f'{dmax:.3f}'
    MR = O / 'positive_control' / 'scale' / 'mlp_reference.csv'
    if MR.exists():
        M_ = pd.read_csv(MR).groupby(['input', 'n_train']).cindex.mean()
        NUM['mlpModLo'] = f'{M_.loc[("module genes", 1000)]:.2f}'
        NUM['mlpModHi'] = f'{M_.loc[("module genes", 6000)]:.2f}'
        NUM['mlpAllHi'] = f'{M_.loc[("all 2,000 genes", 6000)]:.2f}'
PE = O / 'positive_control' / 'decorrelated' / 'edgeprod_runs.csv'
if PE.exists():
    ER = pd.read_csv(PE)
    WE = ER.pivot_table(index=['beta', 'sim'], columns='model', values='cindex')
    for b, tg in ((1.0, 'A'), (2.0, 'B')):
        d_ = (WE['eplasso_string'] - WE['eplasso_shuffled']).xs(b)
        NUM[f'epHnsc{tg}'] = f'{d_.mean():+.3f}'.replace('+', '$+$').replace('-', '$-$')
        NUM[f'epHnsc{tg}Npos'] = int((d_ > 0).sum())
        NUM[f'epHnsc{tg}N'] = len(d_)
        NUM[f'epHnscStr{tg}'] = f'{WE["eplasso_string"].xs(b).mean():.2f}'
PG = O / 'positive_control' / 'scale' / 'diagnostics' / 'runs.csv'
if PG.exists():
    GR = pd.read_csv(PG).groupby(['model', 'n_train'])[['cindex', 'train_cindex']].mean()
    NUM['epScaleLo'] = f'{GR.loc[("edgeprod_lasso_string", 1000), "cindex"]:.2f}'
    NUM['epScaleHi'] = f'{GR.loc[("edgeprod_lasso_string", 6000), "cindex"]:.2f}'
    NUM['epScaleShufLo'] = f'{GR.loc[("edgeprod_lasso_shuffled", 1000), "cindex"]:.2f}'
    NUM['epScaleShufHi'] = f'{GR.loc[("edgeprod_lasso_shuffled", 6000), "cindex"]:.2f}'
    og = GR.loc[[m for m in GR.index.get_level_values(0).unique() if m.endswith('moduleonly')]]['cindex']
    for m_, k_ in (('gcn_moduleonly', 'oraGcn'), ('gcnpool_moduleonly', 'oraPool'), ('sage_moduleonly', 'oraSage')):
        NUM[k_] = f'{GR.loc[(m_, 6000), "cindex"]:.2f}'
    NUM['oraGraphMin'] = f'{og.min():.2f}'
    NUM['oraGraphMax'] = f'{og.max():.2f}'
    tc = GR.loc[['gcn_string', 'gcnpool_string', 'sage_string']]
    NUM['gnnTrainMin'] = f'{tc.train_cindex.min():.2f}'
    NUM['gnnTrainMax'] = f'{tc.train_cindex.max():.2f}'
PM = O / 'positive_control' / 'scale' / 'module_only' / 'runs.csv'
if PM.exists():
    MO = pd.read_csv(PM).groupby(['cfg', 'n_train', 'model']).cindex.mean()
    lt = MO.xs('light')
    strs = [lt.loc[(n, f'{k}_string')] for n in (1000, 6000) for k in ('gcn', 'gcnpool', 'sage', 'gat')]
    shs = [lt.loc[(n, f'{k}_shuffled')] for n in (1000, 6000) for k in ('gcn', 'gcnpool', 'sage', 'gat')]
    ems = [lt.loc[(n, f'{k}_empty')] for n in (1000, 6000) for k in ('gcn', 'sage', 'gat')]
    NUM['moPoolEmpty'] = f'{max(lt.loc[(n, "gcnpool_empty")] for n in (1000, 6000)):.2f}'
    NUM['moStrMin'], NUM['moStrMax'] = f'{min(strs):.2f}', f'{max(strs):.2f}'
    NUM['moShufMin'], NUM['moShufMax'] = f'{min(shs):.2f}', f'{max(shs):.2f}'
    NUM['moEmptyMin'], NUM['moEmptyMax'] = f'{min(ems):.2f}', f'{max(ems):.2f}'
    mn = MO.xs('main')
    NUM['moMainGcn'] = f'{mn.loc[(6000, "gcn_string")]:.2f}'
    NUM['moMainSage'] = f'{mn.loc[(6000, "sage_string")]:.2f}'
    NUM['moMainPool'] = f'{mn.loc[(6000, "gcnpool_string")]:.2f}'
LF = O / 'positive_control' / 'scale' / 'light_full' / 'runs.csv'
if LF.exists():
    LFd = pd.read_csv(LF).groupby(['model', 'n_train']).cindex.mean()
    NUM['lfMin'] = f'{LFd.min():.2f}'
    NUM['lfMax'] = f'{LFd.max():.2f}'
    NUM['lfSageHi'] = f'{LFd.loc[("sage_string", 6000)]:.2f}'
    NUM['lfSageShufHi'] = f'{LFd.loc[("sage_shuffled", 6000)]:.2f}'
GS = O / 'graph_swap' / 'graph_swap.csv'
if GS.exists():
    GS2 = O / 'graph_swap' / 'graph_swap_rev11.csv'
    G_ = pd.concat([pd.read_csv(GS)] + ([pd.read_csv(GS2)] if GS2.exists() else [])).groupby('model').mean(numeric_only=True)
    for k_ in [k for k in ('gcn', 'sage', 'gcnpool', 'gat') if k in G_.index]:
        K = k_.capitalize()
        NUM[f'swap{K}Str'] = f'{G_.loc[k_, "c_string"]:.3f}'
        NUM[f'swap{K}Shuf'] = f'{G_.loc[k_, "c_shuffled"]:.3f}'
        NUM[f'swap{K}None'] = f'{G_.loc[k_, "c_none"]:.3f}'
        NUM[f'swap{K}RhoShuf'] = f'{G_.loc[k_, "rho_shuffled"]:.2f}'
        NUM[f'swap{K}RhoNone'] = f'{G_.loc[k_, "rho_none"]:.2f}'
    NUM['swapN'] = int(pd.read_csv(GS).seed.nunique())
LC = O / 'cv' / 'lightcfg' / 'contrasts.csv'
if LC.exists():
    LCd = pd.read_csv(LC).drop_duplicates('contrast').set_index('contrast')
    for k_, c_ in (('lightGcn', 'gcn_string - gcn_shuffled'), ('lightSage', 'sage_string - sage_shuffled'),
                   ('lightPool', 'gcnpool_string - gcnpool_shuffled')):
        NUM[k_] = f'{LCd.loc[c_, "diff"]:+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM['lightPmin'] = pfmt(LCd.loc[['gcn_string - gcn_shuffled', 'sage_string - sage_shuffled', 'gcnpool_string - gcnpool_shuffled'], 'p'].min())
PL = O / 'positive_control' / 'laplacian_smooth' / 'runs.csv'
if PL.exists():
    LR = pd.read_csv(PL)
    WL = LR.pivot_table(index=['case', 'sim'], columns='model', values='cindex')
    dl = (WL['lapcox_string'] - WL['lapcox_shuffled']).groupby(level=0).mean()
    NUM['lapSmoothMaxAbs'] = f'{dl.abs().max():.3f}'
n0 = len(cases)
for i, (lab, sh, em) in enumerate(extra):
    y = -i
    ax.scatter(sh, np.full(len(sh), y + 0.12), s=8, color=ORANGE, lw=0)
    ax.scatter(em, np.full(len(em), y - 0.12), s=8, color=GREY, lw=0)
    ax.plot([sh.mean()] * 2, [y + 0.02, y + 0.22], color=ORANGE, lw=1.5)
    ax.plot([em.mean()] * 2, [y - 0.22, y - 0.02], color=GREY, lw=1.5)
ax.axvline(0, color=DARK, lw=0.7)
ax.set_yticks(list(range(len(cases), 0, -1)) + [-i for i in range(len(extra))])
ax.set_yticklabels([c[0] for c in cases] + [e[0] for e in extra])
ax.set_xlabel('STRING minus control, C-index')
ax.scatter([], [], s=8, color=ORANGE, label='vs shuffled')
ax.scatter([], [], s=8, color=GREY, label='vs no network')
ax.legend(frameon=False, fontsize=6, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
ax.set_title('a', loc='left', fontweight='bold')
if nullf.exists():
    NR = pd.read_csv(nullf)
    ax = axes[0, 1]
    bins = np.linspace(NR.mean_c.min() - 0.002, NR.mean_c.max() + 0.002, 22)
    ax.hist(NR[NR.graph == 'shuffled'].mean_c, bins=bins, color=ORANGE, alpha=0.6, label='50 rewirings')
    ax.hist(NR[NR.graph == 'string'].mean_c, bins=bins, color=TEAL, alpha=0.6, label='STRING, 50 seeds')
    ax.set_xlabel('Mean CV C-index (25 folds)')
    ax.set_ylabel('Runs')
    ax.legend(frameon=False, fontsize=6, loc='upper left')
    ax.set_title('b', loc='left', fontweight='bold')
    NS = pd.read_csv(O / 'null' / 'gcn' / 'null_summary.csv', index_col=0)['value']
    NUM['nullStr'] = f'{NS.string_mean:.3f}'
    NUM['nullShuf'] = f'{NS.shuffled_mean:.3f}'
    NUM['nullStrSD'] = f'{NS.string_sd:.3f}'
    NUM['nullShufSD'] = f'{NS.shuffled_sd:.3f}'
    NUM['nullDiff'] = f'{NS["diff"]:+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM['nullP'] = pfmt(NS.p_mw)
    NUM['nullFrac'] = f'{100 * NS.frac_shuffled_ge_string_mean:.0f}'
    NUM['nullAUC'] = f'{NS.auc_string_gt_shuffled:.2f}'
    head = float(cv[cv.model == 'gcn_string'].cindex.mean())
    NUM['nullHeadPct'] = f'{100 * (NR[NR.graph == "string"].mean_c < head).mean():.0f}'
    ax.axvline(head, color=DARK, lw=0.8, ls='--')
    ax.text(head, ax.get_ylim()[1] * 0.55, ' main\n run', fontsize=6, va='top')
box_panels(fig)
fig.savefig(FIG / 'fig5_controls.pdf')
fig.savefig(FIG / 'fig5_controls.png')
plt.close(fig)

# ---------------- Figure 5: KM by median development risk, test set ----------------
risks = pd.read_csv(O / 'test' / 'test_risks.csv', index_col=0)
fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.0), sharey=True)
from lifelines.statistics import logrank_test
for ax, m in zip(axes, ['gcn_string', 'gcn_shuffled', 'gcn_empty']):  # the three primary GCN arms
    r = risks[m].to_numpy()
    hi = r > np.median(r)  # standardised scores: test median used only to split into equal halves
    for grp, col, lab in [(~hi, TEAL, 'Lower risk'), (hi, ORANGE, 'Higher risk')]:
        KaplanMeierFitter().fit(t_te[grp] / 365.25, e_te[grp], label=lab).plot_survival_function(ax=ax, color=col, ci_show=False, lw=1.2)
    p = logrank_test(t_te[hi], t_te[~hi], e_te[hi], e_te[~hi]).p_value
    NUM[f'logrank{m.replace("_", "")}'] = pfmt(p)
    ax.set_title(f'{LABEL[m]}\nlog-rank p = {pfmt(p)}', fontsize=6.5)
    ax.set_xlabel('Years')
    ax.set_xlim(0, 5)
    ax.get_legend().remove() if ax.get_legend() else None
axes[0].set_ylabel('Progression-free probability')
axes[0].legend(frameon=False, fontsize=7, loc='lower left')
box_panels(fig)
fig.savefig(FIG / 'figS1_km.pdf')
fig.savefig(FIG / 'figS1_km.png')
plt.close(fig)

# ---------------- numbers.tex ----------------
NUM.update({'nPat': len(clin), 'nEv': int(clin.pfi.sum()), 'nDev': len(dev), 'nDevEv': int(clin.loc[dev, 'pfi'].sum()),
            'nTest': len(test), 'nTestEv': int(clin.loc[test, 'pfi'].sum()), 'nGenesExpr': expr.shape[1]})
_cvo = cvs.loc[[m for m in ORDER if m in cvs.index], 'mean']
NUM['cvMinAll'] = fmt(_cvo.min())
NUM['cvMinAllName'] = LABEL[_cvo.idxmin()].replace('GCN pooled', 'pooled GCN')
NUM['cvMaxAll'] = fmt(_cvo.max())
NUM['cvMaxAllName'] = LABEL[_cvo.idxmax()].replace('GCN pooled', 'pooled GCN').replace('Clinical', 'clinical')
for m in ORDER:
    k = m.replace('_', '')
    NUM[f'cv{k}'] = fmt(cvs.loc[m, 'mean'])
    NUM[f'te{k}'] = fmt(tm[(tm.model == m) & (tm.metric == 'harrell')].value.iloc[0])
for _, r in ccon.iterrows():
    k = r.contrast.replace(' - ', 'vs').replace('_', '')
    NUM[f'cvd{k}'] = f'{r["diff"]:+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM[f'cvlo{k}'] = f'{r.ci_lo:.3f}'.replace('-', '$-$')
    NUM[f'cvhi{k}'] = f'{r.ci_hi:.3f}'.replace('-', '$-$')
    NUM[f'cvp{k}'] = pfmt(r.p)
for _, r in ccon.iterrows():
    NUM['mdd' + r.contrast.replace(' - ', 'vs').replace('_', '')] = f'{r.mdd80:.3f}'
for _, r in tcon.iterrows():
    k = r.contrast.replace(' - ', 'vs').replace('_', '')
    NUM[f'ted{k}'] = f'{r["diff"]:+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM[f'telo{k}'] = f'{r.lo:.3f}'.replace('-', '$-$')
    NUM[f'tehi{k}'] = f'{r.hi:.3f}'.replace('-', '$-$')
    NUM[f'tep{k}'] = pfmt(r.p_boot)
for m in Q.index:
    NUM[f'rhodeg{m.replace("_", "")}'] = f'{Q.loc[m, "rho_degree"]:.2f}'.replace('-', '$-$')
    NUM[f'rhouni{m.replace("_", "")}'] = f'{Q.loc[m, "rho_univariate"]:.2f}'.replace('-', '$-$')
rho = pd.read_csv(O / 'interpret' / 'attribution_spearman.csv', index_col=0)
NUM['rhoStrShuf'] = f'{rho.loc["gcn_string", "gcn_shuffled"]:.2f}'
NUM['rhoStrEmpty'] = f'{rho.loc["gcn_string", "gcn_empty"]:.2f}'
ov = pd.read_csv(O / 'interpret' / 'top_overlap_counts.csv', index_col=0)
NUM['ovStrShuf'] = int(ov.loc['gcn_string', 'gcn_shuffled'])
NUM['ovStrEmpty'] = int(ov.loc['gcn_string', 'gcn_empty'])
NUM['nIsolated'] = int((deg == 0).sum())
NSf = O / 'robustness' / 'network_stats.csv'
if NSf.exists():  # fold medians (same source as Supplementary Table S7)
    NSt = pd.read_csv(NSf).set_index('network')
    NUM['nIsolated'] = int(NSt.loc['STRING $\\geq$700 (main)', 'isolated'])
    NUM['nEdgesMain'] = int(NSt.loc['STRING $\\geq$700 (main)', 'n_edges'])
    NUM['nIsoFourHundred'] = int(NSt.loc['STRING $\\geq$400', 'isolated'])
    NUM['nIsoReactome'] = int(NSt.loc['Reactome co-membership', 'isolated'])
# calibration slopes on the test set
CS = O / 'test' / 'calibration_slope.csv'
if CS.exists():
    CSd = pd.read_csv(CS).set_index('model')
    NUM['calMin'] = f'{CSd.slope.min():.2f}'
    NUM['calMax'] = f'{CSd.slope.max():.2f}'
    NUM['calgcnstring'] = f'{CSd.loc["gcn_string", "slope"]:.2f}'
# module shares (renormalised over linked genes) STRING vs rewirings
MSf = O / 'interpret_rev1' / 'module_shares.csv'
if MSf.exists():
    MSd = pd.read_csv(MSf)
    NUM['nModules'] = len(MSd)
    NUM['nModSig'] = int((MSd.fdr < 0.05).sum())
    NUM['nModHigher'] = int((MSd.ratio > 1).sum())
    GT = O / 'interpret_rev1' / 'module_global_test.csv'
    if GT.exists():
        G = pd.read_csv(GT, index_col=0)['value']
        NUM['modGlobalP'] = pfmt(float(G.p_global_exact))
        NUM['modNperm'] = int(G.n_perm)
# stopping epochs (epoch-logging rerun of the main settings)
EL = O / 'cv' / 'epochlog'
if EL.exists():
    ep = {m: [int(np.load(f)['best_epoch']) for f in (EL / m).glob('*.npz')] for m in ('gcn_string', 'gcn_shuffled', 'gcn_empty')
          if (EL / m).exists()}
    allep = np.concatenate([v for v in ep.values()]) if ep else np.array([])
    if allep.size:
        NUM['epMed'] = int(np.median(allep))
        NUM['epLo'] = int(np.percentile(allep, 25))
        NUM['epHi'] = int(np.percentile(allep, 75))
    # reproducibility: fold C-indices of the rerun vs the main run
    if (EL / 'gcn_string').exists():
        dmax = max(abs(float(np.load(f)['cindex']) - float(np.load(O / 'cv' / 'main' / 'gcn_string' / f.name)['cindex']))
                   for f in (EL / 'gcn_string').glob('*.npz'))
        NUM['reproMax'] = f'{dmax:.3f}'
E = pd.read_csv(O / 'interpret' / 'reactome_enrichment.csv')
NUM['nPathFDR'] = int((E.fdr < 0.05).sum())
U = pd.read_csv(O / 'interpret' / 'univariate_cox.csv')
NUM['nUniFDR'] = int((U.fdr < 0.05).sum())
from hgg.graphs import string_edges, edge_index
NUM['nEdgesMain'] = int(np.median([np.load(f)['n_edges'] for f in (O / 'cv' / 'main' / 'gcn_string').glob('*.npz')]))
if rob is not None:
    R = rob[(rob.control == 'shuffled') & ~rob.primary]
    NUM['robMin'] = f'{R["diff"].min():+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM['robMax'] = f'{R["diff"].max():+.3f}'.replace('+', '$+$').replace('-', '$-$')
    NUM['robNsig'] = int((R.p < 0.05).sum())
    NUM['robN'] = len(R)
    ns = int((R.p < 0.05).sum())
    NUM['robSig'] = 'in none of them' if ns == 0 else f'in {ns} of them'
    _sm = rob[(rob.setting == 'Mean of three training seeds') & (rob.contrast == 'gcn_string - gcn_shuffled')]
    if len(_sm):
        _r = _sm.iloc[0]
        NUM['seedDiff'] = f'{_r["diff"]:+.3f}'.replace('+', '$+$').replace('-', '$-$')
        NUM['seedLo'] = f'{_r.lo:.3f}'.replace('-', '$-$')
        NUM['seedHi'] = f'{_r.hi:.3f}'.replace('-', '$-$')
WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
for k in list(NUM):
    v = NUM[k]
    if isinstance(v, (int, np.integer)):
        NUM[k] = WORDS[v] if 0 <= v <= 10 else f'{v:,}'
with open(TAB / 'numbers.tex', 'w') as f:
    f.write('% generated by code/steps/s08_figures_tables.py -- do not edit\n')
    for k, v in NUM.items():
        if not k.isalpha():
            raise ValueError(f'macro name must be letters only: {k}')
        f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(f'{len(NUM)} numbers written; figures and tables in results/')
