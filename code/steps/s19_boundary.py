"""Step 19: boundary conditions for a network benefit (no new training; reads existing positive-control outputs).

Outputs
  results/figures/fig_boundary.pdf/png   heatmap of STRING minus shuffled C-index by setting and training size
  results/figures/fig_edgeuse.pdf/png    does the trained model use the edges? (real-data graph swap vs module-only control)
  results/tables/table_boundary.tex      rows of the boundary-condition table
  results/tables/numbers_boundary.tex    macros quoted in the text
  outputs/boundary/cells.csv                every heatmap cell with its verdict (cross-check)

Verdict rule (fixed before looking at the map): 'helps' if the mean STRING-minus-shuffled gain is >= 0.02 and the gain is
positive in >= 80% of simulations; 'partly' if the mean gain is >= 0.01 and positive in >= 50%; otherwise 'no help'.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from hgg.figstyle import box_panels
from hgg.data import ROOT

O = ROOT / 'outputs'
P = O / 'positive_control'
FIG = ROOT / 'results' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
TAB = ROOT / 'results' / 'tables'
TAB.mkdir(parents=True, exist_ok=True)
OUT = O / 'boundary'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 6.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300})
TEAL, ORANGE, GREY, DARK = '#0F7C80', '#D9822B', '#9AA5AB', '#1F2A30'
ARCH = {'gcn': 'GCN', 'gcnpool': 'GCN pooled', 'sage': 'SAGE', 'gat': 'GAT', 'eplasso': 'Edge-product Cox',
        'edgeprod_lasso': 'Edge-product Cox', 'lapcox': 'Laplacian Cox'}
WORD = {i: w for i, w in enumerate('zero one two three four five six seven eight nine ten'.split())}
WORD = type('W', (dict,), {'__missing__': lambda self, k: str(k)})(WORD)


def verdict(mean, frac):
    if mean >= 0.02 and frac >= 0.8:
        return 'helps'
    if mean >= 0.01 and frac >= 0.5:
        return 'partly'
    return 'no help'


def gains(df, keys, a_suffix='string', b_suffix='shuffled'):
    """Per-simulation STRING minus shuffled for each architecture. df has 'model' = <arch>_<graph> and 'cindex'."""
    d = df.copy()
    d['arch'] = d['model'].str.rsplit('_', n=1).str[0]
    d['graph'] = d['model'].str.rsplit('_', n=1).str[1]
    w = d.pivot_table(index=keys + ['arch'], columns='graph', values='cindex').reset_index()
    w['gain'] = w[a_suffix] - w[b_suffix]
    if 'empty' in w:
        w['gain_none'] = w[a_suffix] - w['empty']
    return w


def summarise(w, by):
    g = w.groupby(by)
    s = pd.DataFrame({'gain': g['gain'].mean(), 'frac': g['gain'].apply(lambda x: float((x > 0).mean())),
                      'nsim': g['gain'].size(), 'c_string': g['string'].mean()}).reset_index()
    s['verdict'] = [verdict(m, f) for m, f in zip(s['gain'], s['frac'])]
    return s


# ---------------- heatmap cells (decorrelated gene-pair products, beta = 2) ----------------
cells = []
# HNSC expression, all 2,000 genes, main regularisation (positive_control/decorrelated)
dc = pd.read_csv(P / 'decorrelated' / 'runs.csv')
dc = dc[(dc.beta == 2.0) & dc.model.str.contains('_')]
wdc = gains(dc, ['beta', 'sim'])
for _, r in summarise(wdc, ['arch']).iterrows():
    grp = 'Laplacian Cox, 2,000 genes' if r.arch == 'lapcox' else 'GNN, 2,000 genes, main reg.'
    cells.append(dict(group=grp, arch=r.arch, col='HNSC', **r.drop('arch').to_dict()))
ep = pd.read_csv(P / 'decorrelated' / 'edgeprod_runs.csv')
wep = gains(ep[ep.beta == 2.0], ['beta', 'sim'])
for _, r in summarise(wep, ['arch']).iterrows():
    cells.append(dict(group='Edge-product Cox, 2,000 genes', arch='eplasso', col='HNSC', **r.drop('arch').to_dict()))
# pan-cancer, all genes, main regularisation
sc = pd.read_csv(P / 'scale' / 'runs.csv')
sc = sc[sc.model.str.contains('_') & (sc.model != 'ridge')]
for _, r in summarise(gains(sc, ['sim', 'n_train']), ['arch', 'n_train']).iterrows():
    cells.append(dict(group='GNN, 2,000 genes, main reg.', arch=r.arch, col=int(r.n_train),
                      **r.drop(['arch', 'n_train']).to_dict()))
# pan-cancer, all genes, light regularisation
lf = pd.read_csv(P / 'scale' / 'light_full' / 'runs.csv')
for _, r in summarise(gains(lf, ['sim', 'n_train']), ['arch', 'n_train']).iterrows():
    cells.append(dict(group='GNN, 2,000 genes, light reg.', arch=r.arch, col=int(r.n_train),
                      **r.drop(['arch', 'n_train']).to_dict()))
# pan-cancer, 30 module genes only
mo = pd.read_csv(P / 'scale' / 'module_only' / 'runs.csv')
wmo = gains(mo, ['sim', 'n_train', 'cfg'])
for _, r in summarise(wmo, ['arch', 'n_train', 'cfg']).iterrows():
    cells.append(dict(group=f'GNN, 30 module genes, {r.cfg} reg.', arch=r.arch, col=int(r.n_train),
                      **r.drop(['arch', 'n_train', 'cfg']).to_dict()))
# pan-cancer, edge-product Cox on all genes
dg = pd.read_csv(P / 'scale' / 'diagnostics' / 'runs.csv')
dg = dg[dg.model.str.startswith('edgeprod_lasso')]
for _, r in summarise(gains(dg, ['sim', 'n_train']), ['arch', 'n_train']).iterrows():
    cells.append(dict(group='Edge-product Cox, 2,000 genes', arch='eplasso', col=int(r.n_train),
                      **r.drop(['arch', 'n_train']).to_dict()))
C = pd.DataFrame(cells)
C.to_csv(OUT / 'cells.csv', index=False)

GROUPS = ['Edge-product Cox, 2,000 genes', 'GNN, 30 module genes, light reg.', 'GNN, 30 module genes, main reg.',
          'GNN, 2,000 genes, light reg.', 'GNN, 2,000 genes, main reg.', 'Laplacian Cox, 2,000 genes']
COLS = ['HNSC', 330, 1000, 3000, 6000]
ARCH_ORDER = ['eplasso', 'gcn', 'gcnpool', 'sage', 'gat', 'lapcox']
rows = [(g, a) for g in GROUPS for a in ARCH_ORDER if ((C.group == g) & (C.arch == a)).any()]
M = np.full((len(rows), len(COLS)), np.nan)
V = np.full((len(rows), len(COLS)), '', dtype=object)
for i, (g, a) in enumerate(rows):
    for j, c in enumerate(COLS):
        s = C[(C.group == g) & (C.arch == a) & (C.col.astype(str) == str(c))]
        if len(s):
            M[i, j], V[i, j] = s.gain.iloc[0], s.verdict.iloc[0]

fig, ax = plt.subplots(figsize=(5.0, 4.2))
norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=0.3)
cmap = plt.get_cmap('BrBG')
ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect='auto')
SYM = {'helps': '✓', 'partly': '~', 'no help': '✗'}
for i in range(len(rows)):
    for j in range(len(COLS)):
        if np.isnan(M[i, j]):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color='#F2F2F2', lw=0))
            ax.text(j, i, 'not run', ha='center', va='center', fontsize=5, color='#999999')
        else:
            dark = abs(norm(M[i, j]) - 0.5) > 0.35
            ax.text(j, i, f'{SYM[V[i, j]]} {M[i, j]:+.3f}', ha='center', va='center', fontsize=5.8,
                    color='white' if dark else DARK, fontweight='bold' if V[i, j] == 'helps' else 'normal')
ax.set_xticks(range(len(COLS)))
ax.set_xticklabels(['HNSC data\n(n = 330)', 'Pan-cancer\nn = 330', 'Pan-cancer\nn = 1,000', 'Pan-cancer\nn = 3,000', 'Pan-cancer\nn = 6,000'])
ax.xaxis.tick_top()
ax.set_yticks(range(len(rows)))
single = {g for g in GROUPS if sum(1 for gg, _ in rows if gg == g) == 1}
ax.set_yticklabels(['' if g in single else ARCH[a] for g, a in rows])
prev = None
for i, (g, a) in enumerate(rows):
    if g != prev:
        if i:
            ax.axhline(i - 0.5, color='white', lw=2.5)
        n_in = sum(1 for gg, _ in rows if gg == g)
        lab = g.replace(', light reg.', ',\nlight regularisation').replace(', main reg.', ',\nmain regularisation')
        ax.text(-0.55 if g in single else -1.62, i - 0.5 + n_in / 2, lab, ha='right', va='center', fontsize=6,
                color=DARK, fontweight='bold', transform=ax.transData)
        prev = g
ax.axvline(0.5, color='white', lw=2.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
fig.text(0.99, 0.01, '✓ helps (gain ≥ 0.02, positive in ≥ 80% of simulations)   ~ partly   '
         '✗ no help', ha='right', fontsize=5.5, color=DARK)
fig.subplots_adjust(left=0.42, right=0.985, top=0.9, bottom=0.07)
box_panels(fig, relayout=False)
fig.savefig(FIG / 'fig_boundary.pdf')
fig.savefig(FIG / 'fig_boundary.png')
plt.close(fig)

# ---------------- does the trained model use the edges? ----------------
GS2 = O / 'graph_swap' / 'graph_swap_rev11.csv'
gs = pd.concat([pd.read_csv(O / 'graph_swap' / 'graph_swap.csv')] + ([pd.read_csv(GS2)] if GS2.exists() else []))
SWAP = [k for k in ('gcn', 'gcnpool', 'sage', 'gat') if k in set(gs.model)]
fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.1), gridspec_kw={'width_ratios': [1.5, 1.3]})
ax = axs[0]
for k, m in enumerate(SWAP):
    d = gs[gs.model == m]
    x0 = k * 4
    for s in d.itertuples():
        ax.plot([x0, x0 + 1, x0 + 2], [s.c_string, s.c_shuffled, s.c_none], color=GREY, lw=0.5, alpha=0.7)
    for off, col, c in [(0, 'c_string', TEAL), (1, 'c_shuffled', ORANGE), (2, 'c_none', GREY)]:
        ax.scatter(np.full(len(d), x0 + off), d[col], s=8, color=c, zorder=3, lw=0)
ax.set_xticks([4 * k + o for k in range(len(SWAP)) for o in range(3)])
ax.set_xticklabels(['STRING', 'Shuffled', 'None'] * len(SWAP), rotation=60, ha='right', fontsize=5.5)
for k, m in enumerate(SWAP):
    ax.text(4 * k + 1, 0.685, ARCH[m], ha='center', fontsize=6)
ax.set_ylim(0.40, 0.70)
ax.set_ylabel('Test C-index')
ax.set_title('(a) Real data: graph swapped\nat prediction time', fontsize=6.5, loc='left')
ax = axs[1]
d6 = mo[(mo.n_train == 6000) & (mo.cfg == 'light')].copy()
d6['arch'] = d6.model.str.rsplit('_', n=1).str[0]
d6['graph'] = d6.model.str.rsplit('_', n=1).str[1]
for k, a in enumerate(['gcn', 'gcnpool', 'sage', 'gat']):
    for off, g, c in [(-0.27, 'string', TEAL), (0, 'shuffled', ORANGE), (0.27, 'empty', GREY)]:
        v = d6[(d6.arch == a) & (d6.graph == g)].cindex
        ax.bar(k + off, v.mean(), width=0.25, color=c, alpha=0.85, label={'string': 'STRING', 'shuffled': 'Shuffled',
                                                                         'empty': 'No network'}[g] if k == 0 else None)
        ax.scatter(np.full(len(v), k + off), v, s=4, color=DARK, zorder=3, lw=0)
ax.axhline(0.5, color=DARK, lw=0.5, ls=':')
ax.set_xticks(range(4))
ax.set_xticklabels(['GCN', 'GCN\npooled', 'SAGE', 'GAT'])
ax.set_ylim(0.45, 0.9)
ax.set_title('(b) Positive control: 30 module genes,\nlight regularisation, n = 6,000', fontsize=6.5, loc='left')
ax.legend(frameon=False, fontsize=5.5, ncol=3, loc='upper left')
box_panels(fig)
fig.savefig(FIG / 'fig_edgeuse.pdf')
fig.savefig(FIG / 'fig_edgeuse.png')
plt.close(fig)

# ---------------- numbers ----------------
NUM = {}


def f3(x, sign=True):
    s = f'{x:+.3f}' if sign else f'{x:.3f}'
    return s.replace('+', '$+$').replace('-', '$-$')


def f2(x):
    return f'{x:.2f}'


def cell(g, a=None, col=None):
    s = C[C.group == g]
    if a is not None:
        s = s[s.arch == a]
    if col is not None:
        s = s[s.col.astype(str) == str(col)]
    return s


mol = cell('GNN, 30 module genes, light reg.')
NUM['bcMoLightMin'], NUM['bcMoLightMax'] = f3(mol.gain.min()), f3(mol.gain.max())
NUM['bcMoLightNhelp'] = WORD[int((mol.verdict == 'helps').sum())]
m3 = mol[mol.col.astype(str) == '330']
NUM['bcMoThreeMin'], NUM['bcMoThreeMax'] = f3(m3.gain.min()), f3(m3.gain.max())
NUM['bcMoThreeNhelp'], NUM['bcMoThreeN'] = WORD[int((m3.verdict == 'helps').sum())], WORD[len(m3)]
NUM['bcMoLightN'] = WORD[len(mol)]
mom = cell('GNN, 30 module genes, main reg.')
NUM['bcMoMainNhelp'] = WORD[int((mom.verdict == 'helps').sum())]
NUM['bcMoMainN'] = WORD[len(mom)]
alm = cell('GNN, 2,000 genes, main reg.')
NUM['bcAllMainMaxAbs'] = f3(alm.gain.abs().max(), sign=False)
NUM['bcAllMainNhelp'] = WORD[int((alm.verdict == 'helps').sum())]
all_ = cell('GNN, 2,000 genes, light reg.')
NUM['bcAllLightSage'] = f3(cell('GNN, 2,000 genes, light reg.', 'sage', 6000).gain.iloc[0])
NUM['bcAllLightOtherMaxAbs'] = f3(all_[~((all_.arch == 'sage') & (all_.col.astype(str) == '6000'))].gain.abs().max(),
                                  sign=False)
eps = cell('Edge-product Cox, 2,000 genes')
NUM['bcEpHnsc'] = f3(eps[eps.col == 'HNSC'].gain.iloc[0])
NUM['bcEpLo'] = f3(eps[eps.col.astype(str) == '1000'].gain.iloc[0])
NUM['bcEpHi'] = f3(eps[eps.col.astype(str) == '6000'].gain.iloc[0])
NUM['bcLapHnsc'] = f3(cell('Laplacian Cox, 2,000 genes').gain.iloc[0])
d_sw = gs.assign(ds=gs.c_string - gs.c_shuffled, dn=gs.c_string - gs.c_none).groupby('model')[['ds', 'dn']].mean()
NUM['bcSwapMaxAbs'] = f3(np.abs(d_sw.values).max(), sign=False)
w6 = wmo[(wmo.n_train == 6000) & (wmo.cfg == 'light')]
NUM['bcMoSixMin'], NUM['bcMoSixMax'] = f3(w6.groupby('arch').gain.mean().min()), f3(w6.groupby('arch').gain.mean().max())
NUM['bcMoSixNoneMin'] = f3(w6.groupby('arch').gain_none.mean().min())
NUM['bcMoSixNoneMax'] = f3(w6.groupby('arch').gain_none.mean().max())
NUM['bcNcells'] = str(len(C))
NUM['bcNhelp'] = WORD.get(int((C.verdict == 'helps').sum()), str(int((C.verdict == 'helps').sum())))

# HNSC-size additive and correlated controls for the table
pc = pd.read_csv(P / 'positive_control_runs.csv')
pc = pc[pc.beta == 1.0].pivot_table(index=['signal', 'sim'], columns='graph', values='cindex').reset_index()
pc['gs'], pc['ge'] = pc.string - pc.shuffled, pc.string - pc.empty
nz = pd.read_csv(P / 'noisy' / 'runs.csv')
nz = nz[nz.signal == 'module'].pivot_table(index=['sigma', 'sim'], columns='graph', values='cindex').reset_index()
nz['gs'], nz['ge'] = nz.string - nz.shuffled, nz.string - nz.empty
it = pd.read_csv(P / 'interaction' / 'runs.csv')
wit = gains(it[it.beta == 2.0], ['beta', 'sim'])
itp = wit[wit.arch == 'gcnpool']
ridge_it = it[(it.beta == 2.0) & (it.model == 'ridge')].cindex.mean()


def rng(x):
    return f'{f3(x.groupby(level=0).mean().min()) if hasattr(x, "groupby") and False else f3(x.min())} to {f3(x.max())}'


def mean_rng(x):
    return f'{f3(x.mean())} ({f3(x.min())} to {f3(x.max())})'


mod = pc[pc.signal == 'module']
NUM['bcAddMod'] = f3(mod.gs.mean())
NUM['bcAddNoisyMax'] = f3(nz.groupby('sigma').gs.mean().abs().max(), sign=False)
rows_tex = []


def row(*cols):
    rows_tex.append(' & '.join(cols) + r' \\')


arch_means = lambda s: f'{f3(s.gain.min())} to {f3(s.gain.max())}'
row('Additive: module mean', 'GCN, 2,000 genes', '330', mean_rng(mod.gs), 'No help',
    'A weighted sum of genes recovers it')
row('Additive: noisy module copies', 'GCN, 2,000 genes', '330',
    f'{f3(-nz.groupby("sigma").gs.mean().abs().max())} to {f3(nz.groupby("sigma").gs.mean().abs().max())}', 'No help',
    'The copies can be averaged without a network')
row('Gene-pair products, correlated genes', 'GCN pooled, 2,000 genes', '330', mean_rng(itp.gain), 'Partly',
    f'Beats shuffled edges but not ridge Cox ({f2(ridge_it)}): linear terms approximate the products')
hn = C[(C.col == 'HNSC') & (C.group == 'GNN, 2,000 genes, main reg.')]
row('Gene-pair products, independent genes', 'GNN (four types), 2,000 genes', '330', arch_means(hn), 'No help',
    'Too few patients to find 30 relevant genes among 2,000')
row('Gene-pair products, independent genes', 'Edge-product Cox, 2,000 genes', '330',
    mean_rng(wep.gain), 'Helps (large effect only)',
    'Selects individual edges; no gain at $\\beta=1$')
row('Gene-pair products, independent genes', 'Edge-product Cox, 2,000 genes', '1,000--6,000',
    f'{NUM["bcEpLo"]} to {NUM["bcEpHi"]}', 'Helps', 'The true edges are selected reliably')
row('Gene-pair products, independent genes', 'GNN (three types), 2,000 genes, main or light reg.', '330--6,000',
    f'{f3(pd.concat([alm, all_]).gain.min())} to {f3(pd.concat([alm, all_]).gain.max())}',
    'No help; SAGE, light, 6,000: ' + cell('GNN, 2,000 genes, light reg.', 'sage', 6000).verdict.iloc[0],
    'Message passing over all genes dilutes the 30 relevant ones')
for lab_n, sel in (('330', mol.col.astype(str) == '330'), ('1,000--6,000', mol.col.astype(str) != '330')):
    sub = mol[sel]
    nh = int((sub.verdict == 'helps').sum())
    row('Gene-pair products, independent genes', 'GNN (four types), 30 module genes, light reg.', lab_n,
        arch_means(sub), 'Helps' if nh == len(sub) else f'Helps in {WORD[nh]} of {WORD[len(sub)]}',
        'Given the relevant genes, the GNNs learn through the true edges')
row('Gene-pair products, independent genes', 'GNN (four types), 30 module genes, main reg.', '330--6,000',
    arch_means(mom), f'Partly ({NUM["bcMoMainNhelp"]} of {NUM["bcMoMainN"]} settings help)',
    'Heavier regularization stops most from learning')
row('Real data, graph swapped at prediction', ('Four GNN types' if len(SWAP) == 4 else 'GCN and SAGE') + ', 2,000 genes', '415',
    f'at most {NUM["bcSwapMaxAbs"]}', 'Edges unused', 'Predictions are almost unchanged without the network')
(TAB / 'table_boundary.tex').write_text('\n'.join(rows_tex) + '\n')
(TAB / 'numbers_boundary.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in NUM.items()))

# cross-check against the source tables
assert abs(C[(C.group == 'Edge-product Cox, 2,000 genes') & (C.col.astype(str) == '6000')].c_string.iloc[0] - 0.850) < 0.005
assert abs(C[(C.group == 'GNN, 30 module genes, light reg.') & (C.arch == 'sage') & (C.col.astype(str) == '6000')]
           .c_string.iloc[0] - 0.849) < 0.005
print(C.pivot_table(index=['group', 'arch'], columns='col', values='gain', aggfunc='first').round(3).to_string())
print(NUM)
