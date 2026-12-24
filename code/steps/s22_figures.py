"""Step 22: final, informative versions of the data figures (main Figs 2-6, supplementary Figs S1 and S3).

Runs after s08 (numbers, tables) and s19 (boundary cells); it only draws and overwrites the figure files, so every
number in the text still comes from s08/s19. Design rules: form chosen by the job of the data;
colour by job (BIO/SHUF/NONE identity, validated palette; one diverging scale for gains); message titles; direct labels
and annotations drawn from the data; the no-network condition always carries a second cue (hollow marker or label).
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
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import mannwhitneyu
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from hgg.figstyle import box_panels, setup, BIO, SHUF, NONE, INK, MID, RULE, FAINT
from hgg.data import load_processed, PROC, ROOT

setup()
O = ROOT / 'outputs'
FIG = ROOT / 'results' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
P = O / 'positive_control'


def sg(x, d=3):
    return f'{x:+.{d}f}'.replace('-', '−')


def pf(p):
    return '< 0.001' if p < 0.001 else (f'{p:.3f}' if p < 0.01 else f'{p:.2f}')


def save(fig, name):
    box_panels(fig)
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png')
    plt.close(fig)
    print('written', name)


def cond_color(m):
    return BIO if ('string' in m or m == 'gcn_reactome') else SHUF if 'shuffled' in m else NONE


def dot(ax, x, y, c, hollow=False, s=16, z=4, marker='o'):
    ax.scatter(x, y, s=s, marker=marker, facecolors='white' if hollow else c, edgecolors=c,
               linewidths=0.9 if hollow else 0.4, zorder=z)


# =============================================================== Fig 2: real-data contrasts (fig3_contrasts)
ccon = pd.read_csv(O / 'cv' / 'main' / 'contrasts.csv').drop_duplicates('contrast').set_index('contrast')
tcon = pd.read_csv(O / 'test' / 'test_contrasts.csv').drop_duplicates('contrast').set_index('contrast')
rob = pd.read_csv(O / 'robustness' / 'robustness_contrasts.csv')
import matplotlib.transforms as mtrans
fig, axa = plt.subplots(figsize=(5.0, 2.75))
groups = [('GCN', [('gcn_string - gcn_shuffled', 'STRING vs shuffled'), ('gcn_string - gcn_empty', 'STRING vs none')]),
          ('GAT', [('gat_string - gat_shuffled', 'STRING vs shuffled'), ('gat_string - gat_empty', 'STRING vs none')]),
          ('GCN, Reactome', [('gcn_reactome - gcn_shuffled', 'Reactome vs shuffled STRING'),
                   ('gcn_reactome - gcn_empty', 'Reactome vs none')])]
ax = axa
TA = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
y, yt, yl = 0, [], []
for g, rows in groups:
    y -= 0.75
    ax.text(-0.01, y, g, transform=TA, fontsize=6.3, weight='bold', color=INK, ha='right', va='center')
    for k, lab in rows:
        y -= 1
        r = ccon.loc[k]
        ax.add_patch(Rectangle((-r.mdd80, y - 0.4), 2 * r.mdd80, 0.8, fc=FAINT, ec='none', zorder=0))
        ax.plot([r.ci_lo, r.ci_hi], [y + 0.15] * 2, color=INK, lw=1.0, zorder=3)
        dot(ax, [r['diff']], [y + 0.15], INK, s=18)
        tt = ''
        if k in tcon.index:
            t = tcon.loc[k]
            ax.plot([t.lo, t.hi], [y - 0.17] * 2, color=MID, lw=0.8, zorder=3)
            dot(ax, [t['diff']], [y - 0.17], MID, hollow=True, s=16)
            tt = f'{sg(t["diff"])}'
        ax.text(1.03, y, f'{sg(r["diff"])}  ({sg(r.ci_lo, 2)}, {sg(r.ci_hi, 2)})', transform=TA, fontsize=5.8,
                va='center', color=INK)
        ax.text(1.80, y, tt, transform=TA, fontsize=5.8, va='center', color=MID, ha='right')
        yt.append(y)
        yl.append(lab)
ax.axvline(0, color=INK, lw=0.6, zorder=2)
ax.set_xlim(-0.13, 0.15)
ax.set_ylim(y - 0.7, 0.9)
ax.set_yticks(yt)
ax.set_yticklabels(yl)
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1])
ax.set_xticklabels(['\u22120.10', '\u22120.05', '0', '0.05', '0.10'])
ax.set_xlabel('Difference in C-index, biological network minus control')
ax.text(1.03, 0.35, 'CV (95% CI)', transform=TA, fontsize=5.6, color=MID, weight='bold')
ax.text(1.80, 0.35, 'test', transform=TA, fontsize=5.6, color=MID, weight='bold', ha='right')
ax.text(-0.004, 0.35, '\u2190 control better', fontsize=5.4, color=MID, ha='right')
ax.text(0.004, 0.35, 'network better \u2192', fontsize=5.4, color=MID, ha='left')
handles = [Line2D([], [], color=INK, marker='o', ms=4, lw=1, label='cross-validation, 25 folds (95% CI)'),
           Line2D([], [], color=MID, marker='o', ms=4, mfc='white', lw=0.8, label='held-out test set (95% CI)'),
           Rectangle((0, 0), 1, 1, fc=FAINT, ec='none', label='\u00b1 smallest detectable difference (80% power)')]
ax.legend(handles=handles, frameon=False, loc='upper left', bbox_to_anchor=(-0.70, -0.30), ncol=2, fontsize=5.5,
          handlelength=1.6, columnspacing=1.0)
ax.set_title(' ', loc='left')
ax.msg = 'No biological network beat its controls'
fig.subplots_adjust(left=0.31, right=0.665, top=0.90, bottom=0.30)
box_panels(fig, relayout=False)
fig.savefig(FIG / 'fig3_contrasts.pdf')
fig.savefig(FIG / 'fig3_contrasts.png')
plt.close(fig)
print('written fig3_contrasts')
# ---- supplementary Fig. S2: every sensitivity analysis (formerly Fig. 2b)
fig, axb = plt.subplots(figsize=(5.0, 3.9))
R = rob[rob.control == 'shuffled'].copy()
R['lab'] = (R.setting.str.replace('Main analysis (GCN, STRING)', 'Main analysis (GCN, STRING)', regex=False)
            .str.replace('experimental/database', 'exp./db.', regex=False))
R.loc[R.primary & (R.lab != 'Main analysis (GCN, STRING)'), 'lab'] = R.loc[R.primary & (R.lab != 'Main analysis (GCN, STRING)'), 'lab'] + ' (primary)'
R = R.sort_values('diff')
ax = axb
for i, r in enumerate(R.itertuples()):
    main = bool(r.primary)
    c = BIO if main else INK
    ax.plot([r.lo, r.hi], [i, i], color=c, lw=1.2 if main else 0.8, zorder=3)
    dot(ax, [r.diff], [i], c, s=20 if main else 12)
    ax.text(1.03, i, f'{sg(r.diff)}  ({sg(r.lo, 2)}, {sg(r.hi, 2)})', transform=mtrans.blended_transform_factory(
        ax.transAxes, ax.transData), fontsize=5.6, va='center', color=c)
ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(range(len(R)))
ax.set_yticklabels(R.lab)
for tl in ax.get_yticklabels():
    if tl.get_text().startswith('Main analysis') or tl.get_text().endswith('(primary)'):
        tl.set_color(BIO)
        tl.set_fontweight('bold')
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.set_xlim(-0.13, 0.15)
ax.set_ylim(-2.6, len(R) - 0.2)
ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1])
ax.set_xticklabels(['\u22120.10', '\u22120.05', '0', '0.05', '0.10'])
ax.set_xlabel('Difference in C-index, biological minus shuffled network (cross-validation)')
sens = R[~R.primary]
ax.text(0.0, -1.7, f'{len(sens)} other settings: differences {sg(sens["diff"].min())} to {sg(sens["diff"].max())}, '
        f'none significant (all p \u2265 {pf(sens.p.min())})', ha='center', va='center', fontsize=5.8, color=INK,
        bbox=dict(fc='white', ec=RULE, lw=0.5, boxstyle='round,pad=0.35'))
ax.set_title(' ', loc='left')
ax.msg = 'The answer did not change in any sensitivity analysis'
fig.subplots_adjust(left=0.36, right=0.74, top=0.91, bottom=0.11)
box_panels(fig, relayout=False)
fig.savefig(FIG / 'figS2_sensitivity.pdf')
fig.savefig(FIG / 'figS2_sensitivity.png')
plt.close(fig)
print('written figS2_sensitivity')


# =============================================================== Fig 3: does the model use the edges? (fig_edgeuse)
gs = pd.concat([pd.read_csv(O / 'graph_swap' / 'graph_swap.csv')] +
               ([pd.read_csv(O / 'graph_swap' / 'graph_swap_rev11.csv')]
                if (O / 'graph_swap' / 'graph_swap_rev11.csv').exists() else []))
ARCH = {'gcn': 'GCN', 'gcnpool': 'GCN pooled', 'sage': 'SAGE', 'gat': 'GAT'}
models = [m for m in ('gcn', 'gcnpool', 'sage', 'gat') if m in set(gs.model)]
mo = pd.read_csv(P / 'scale' / 'module_only' / 'runs.csv')
fig, (axa, axb) = plt.subplots(1, 2, figsize=(5.0, 2.95), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axa
for k, m in enumerate(models):
    d = gs[gs.model == m]
    xs = np.array([0, 1, 2]) * 0.55 + k * 2.2
    for s in d.itertuples():
        ax.plot(xs, [s.c_string, s.c_shuffled, s.c_none], color=RULE, lw=0.6, zorder=1)
    for x, col, c, h in zip(xs, ['c_string', 'c_shuffled', 'c_none'], [BIO, SHUF, NONE], [False, False, True]):
        dot(ax, [x] * len(d), d[col], c, hollow=h, s=10, z=3)
        ax.plot([x - 0.17, x + 0.17], [d[col].mean()] * 2, color=c, lw=1.8, zorder=4)
    dlt = (d.c_shuffled - d.c_string).mean()
    ax.text(xs[1], 0.405, f'{ARCH[m]}', ha='center', fontsize=6.2, weight='bold')
    ax.text(xs[1], 0.372, f'Δ {sg(dlt)}\nrank ρ {d.rho_shuffled.mean():.2f}', ha='center', va='top',
            fontsize=5.4, color=MID, linespacing=1.15)
ax.set_xticks([])
ax.spines['bottom'].set_visible(False)
ax.set_ylim(0.30, 0.76)
ax.set_ylabel('Test C-index')
ax.text(0.02, 0.985, 'each line: one trained model scored with its own network,\na shuffled one or none (no retraining)\n'
        '\u0394: shuffled minus own;  \u03c1: agreement of patient risk ranks',
        transform=ax.transAxes, fontsize=5.1, color=MID, va='top', linespacing=1.2)
ax.set_title('a', loc='left', fontweight='bold')
ax.msg = 'Real data: swapping the network changes little'
ax = axb
d6 = mo[(mo.n_train == 6000) & (mo.cfg == 'light')].copy()
d6['arch'] = d6.model.str.rsplit('_', n=1).str[0]
d6['graph'] = d6.model.str.rsplit('_', n=1).str[1]
for k, a in enumerate(['gcn', 'gcnpool', 'sage', 'gat']):
    xs = k * 1.0 + np.array([-0.27, 0, 0.27])
    means = []
    for x, g, c, h in zip(xs, ['string', 'shuffled', 'empty'], [BIO, SHUF, NONE], [False, False, True]):
        v = d6[(d6.arch == a) & (d6.graph == g)].cindex
        means.append(v.mean())
        ax.plot([x, x], [0.5, v.mean()], color=c, lw=3.2, alpha=0.35, solid_capstyle='butt', zorder=2)
        dot(ax, [x] * len(v), v, c, hollow=h, s=9, z=4)
    ax.text(xs[0] + 0.13, max(means[0], means[1]) + 0.035, sg(means[0] - means[1], 2), ha='center', fontsize=5.6,
            color=BIO, weight='bold')
ax.axhline(0.5, color=MID, lw=0.5, ls=':')
ax.text(0.5, 0.505, 'chance', fontsize=5.2, color=MID, ha='center', va='bottom')
ax.set_xticks(range(4))
ax.set_xticklabels(['GCN', 'GCN\npooled', 'SAGE', 'GAT'])
ax.set_ylim(0.44, 1.06)
ax.set_ylabel('Test C-index')
handles = [Line2D([], [], color=BIO, marker='o', ls='', ms=4, label='biological'),
           Line2D([], [], color=SHUF, marker='o', ls='', ms=4, label='shuffled'),
           Line2D([], [], color=NONE, marker='o', mfc='white', ls='', ms=4, label='no network')]
ax.legend(handles=handles, frameon=False, ncol=3, loc='upper left', fontsize=5.3, handletextpad=0.15,
          columnspacing=0.5, borderaxespad=0.2)
ax.set_xlabel('gene-pair signal, 30 module genes, 6,000 patients\nnumbers: gain over the shuffled network',
              fontsize=5.4, color=MID, linespacing=1.2)
ax.set_title('b', loc='left', fontweight='bold')
ax.msg = 'Positive control: the true network is needed'
fig.subplots_adjust(left=0.09, right=0.985, wspace=0.28, bottom=0.21, top=0.87)
box_panels(fig, relayout=False)
fig.savefig(FIG / 'fig_edgeuse.pdf')
fig.savefig(FIG / 'fig_edgeuse.png')
plt.close(fig)
print('written fig_edgeuse')

# =============================================================== Fig 4: positive controls + empirical null (fig5_controls)
PC = pd.read_csv(P / 'positive_control_runs.csv')
PN = pd.read_csv(P / 'noisy' / 'runs.csv')
DR = pd.read_csv(P / 'decorrelated' / 'runs.csv')


def pcdiff(D, key, val, sig):
    Wd = D[D.signal == sig].pivot_table(index=[key, 'sim'], columns='graph', values='cindex').reset_index()
    Wd = Wd[Wd[key] == val]
    return (Wd['string'] - Wd['shuffled']).to_numpy(), (Wd['string'] - Wd['empty']).to_numpy()


add = [('module mean', *pcdiff(PC, 'beta', 1.0, 'module')), ('scattered genes, mean', *pcdiff(PC, 'beta', 1.0, 'scattered')),
       ('noisy module copies, σ = 1', *pcdiff(PN, 'sigma', 1.0, 'module')),
       ('noisy module copies, σ = 2', *pcdiff(PN, 'sigma', 2.0, 'module')),
       ('noisy module copies, σ = 4', *pcdiff(PN, 'sigma', 4.0, 'module'))]
WD = DR.pivot_table(index=['beta', 'sim'], columns='model', values='cindex').xs(2.0)
pairs = [(lab, (WD[f'{f}_string'] - WD[f'{f}_shuffled']).to_numpy(),
          (WD[f'{f}_string'] - WD['ridge' if f == 'lapcox' else f'{f}_empty']).to_numpy())
         for f, lab in [('gcn', 'GCN'), ('gcnpool', 'GCN pooled'), ('sage', 'SAGE'), ('gat', 'GAT'),
                        ('lapcox', 'Laplacian Cox')]]
NR = pd.read_csv(O / 'null' / 'gcn' / 'null_runs.csv')
cvm = pd.read_csv(O / 'cv' / 'main' / 'fold_cindex.csv')
fig, (axa, axb) = plt.subplots(1, 2, figsize=(5.0, 3.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axa
y, yt, yl = 0, [], []
for head, rows in [('Additive signals (per-gene GCN)', add), ('Linked gene pairs, independent genes, β = 2', pairs)]:
    y -= 0.7 if not yt else 1.0
    ax.text(-0.80, y + 0.05, head, transform=mtrans.blended_transform_factory(ax.transAxes, ax.transData),
            fontsize=6.0, weight='bold', ha='left', va='center')
    for lab, sh, em in rows:
        y -= 1
        jit = np.random.default_rng(len(yt)).uniform(-0.07, 0.07, len(sh))
        dot(ax, sh, y + 0.16 + jit, SHUF, s=8)
        dot(ax, em, y - 0.16 + jit, NONE, hollow=True, s=8)
        ax.plot([sh.mean()] * 2, [y + 0.0, y + 0.34], color=SHUF, lw=1.6)
        ax.plot([em.mean()] * 2, [y - 0.34, y - 0.0], color=NONE, lw=1.6)
        yt.append(y)
        yl.append(lab)
ax.axvspan(-0.02, 0.02, color=FAINT, zorder=0)
ax.axvline(0, color=INK, lw=0.6)
ax.set_yticks(yt)
ax.set_yticklabels(yl)
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.set_xlim(-0.068, 0.068)
ax.set_xticks([-0.05, -0.025, 0, 0.025, 0.05])
ax.set_xticklabels(['\u22120.05', '', '0', '', '0.05'])
ax.set_ylim(y - 0.8, 0.9)
ax.set_xlabel('Gain from the biological network, C-index')
ax.text(0.0, 0.25, 'shaded: |gain| < 0.02', fontsize=5.2, color=MID, ha='center', va='bottom')
handles = [Line2D([], [], color=SHUF, marker='o', ls='', ms=3.5, label='vs shuffled network'),
           Line2D([], [], color=NONE, marker='o', mfc='white', ls='', ms=3.5, label='vs no network (ridge for Laplacian)'),
           Line2D([], [], color=INK, lw=1.6, label='mean')]
ax.legend(handles=handles, frameon=False, loc='upper left', bbox_to_anchor=(-0.80, -0.13), ncol=3, fontsize=5.4,
          handletextpad=0.3, columnspacing=1.0)
ax.set_title('a', loc='left', fontweight='bold')
ax.msg = 'Planted signals at cohort size: no gain'
ax = axb
head = float(cvm[cvm.model == 'gcn_string'].cindex.mean())
s1 = NR[NR.graph == 'string'].mean_c.to_numpy()
s0 = NR[NR.graph == 'shuffled'].mean_c.to_numpy()
p_mw = mannwhitneyu(s1, s0).pvalue
for yy, v, c, lab in [(1, s1, BIO, '50 seeds,\nSTRING'), (0, s0, SHUF, '50 rewirings,\nshuffled')]:
    jit = np.random.default_rng(int(yy) + 5).uniform(-0.18, 0.18, len(v))
    dot(ax, v, yy + jit, c, s=9)
    ax.plot([v.mean()] * 2, [yy - 0.3, yy + 0.3], color=INK, lw=1.4, zorder=5)
    ax.text(v.mean(), yy + 0.36, f'{v.mean():.3f}', ha='center', fontsize=5.6, weight='bold')
ax.axvline(head, color=MID, lw=0.7, ls='--')
ax.text(head + 0.0008, -0.62, 'main\nanalysis', fontsize=5.2, color=MID, ha='left', va='top', linespacing=1.05)
ax.set_yticks([1, 0])
ax.set_yticklabels(['50 seeds,\nSTRING', '50 rewirings,\nshuffled'])
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.set_ylim(-0.9, 1.65)
ax.set_xlabel('Mean CV C-index')
ax.text(0.97, 0.97, f'Mann–Whitney p = {pf(p_mw)}', transform=ax.transAxes, ha='right', va='top', fontsize=5.6,
        bbox=dict(fc='white', ec=RULE, lw=0.5, boxstyle='round,pad=0.3'))
ax.set_title('b', loc='left', fontweight='bold')
ax.msg = 'Same as random networks'
fig.subplots_adjust(left=0.29, right=0.985, wspace=0.62, bottom=0.17, top=0.9)
box_panels(fig, relayout=False)
fig.savefig(FIG / 'fig5_controls.pdf')
fig.savefig(FIG / 'fig5_controls.png')
plt.close(fig)
print('written fig5_controls')

# =============================================================== Fig 5: boundary map (fig_boundary)
C = pd.read_csv(O / 'boundary' / 'cells.csv')
GROUPS = ['Edge-product Cox, 2,000 genes', 'GNN, 30 module genes, light reg.', 'GNN, 30 module genes, main reg.',
          'GNN, 2,000 genes, light reg.', 'GNN, 2,000 genes, main reg.', 'Laplacian Cox, 2,000 genes']
GLAB = {'Edge-product Cox, 2,000 genes': 'Edge-product Cox\nall 2,000 genes',
        'GNN, 30 module genes, light reg.': 'GNNs given the\n30 relevant genes,\nlight regularization',
        'GNN, 30 module genes, main reg.': 'GNNs given the\n30 relevant genes,\nmain regularization',
        'GNN, 2,000 genes, light reg.': 'GNNs on all\n2,000 genes,\nlight regularization',
        'GNN, 2,000 genes, main reg.': 'GNNs on all\n2,000 genes,\nmain regularization',
        'Laplacian Cox, 2,000 genes': 'Laplacian Cox\nall 2,000 genes'}
COLS = ['HNSC', '330', '1000', '3000', '6000']
AO = ['eplasso', 'gcn', 'gcnpool', 'sage', 'gat', 'lapcox']
AL = {'eplasso': '', 'lapcox': '', 'gcn': 'GCN', 'gcnpool': 'GCN pooled', 'sage': 'SAGE', 'gat': 'GAT'}
rows = [(g, a) for g in GROUPS for a in AO if ((C.group == g) & (C.arch == a)).any()]
fig, ax = plt.subplots(figsize=(5.0, 4.5))
norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=0.3)
cmap = plt.get_cmap('BrBG')
SYM = {'helps': '✓', 'partly': '~', 'no help': '✗'}
for i, (g, a) in enumerate(rows):
    for j, c in enumerate(COLS):
        s = C[(C.group == g) & (C.arch == a) & (C.col.astype(str) == c)]
        xx = j + (0.25 if j > 0 else 0)
        if len(s):
            v, vd = s.gain.iloc[0], s.verdict.iloc[0]
            ax.add_patch(Rectangle((xx - 0.47, -i - 0.45), 0.94, 0.9, fc=cmap(norm(v)), ec='white', lw=0.8))
            dark = abs(norm(v) - 0.5) > 0.33
            ax.text(xx, -i, f'{SYM[vd]} {sg(v)}', ha='center', va='center', fontsize=5.8, family='DejaVu Sans',
                    color='white' if dark else INK, weight='bold' if vd == 'helps' else 'normal')
        else:
            ax.add_patch(Rectangle((xx - 0.47, -i - 0.45), 0.94, 0.9, fc='white', ec=FAINT, lw=0.6,
                                   hatch='////', alpha=0.6))
    ax.text(-0.6, -i, AL[a], ha='right', va='center', fontsize=6)
prev, i0 = None, 0
for i, (g, a) in enumerate(rows + [(None, None)]):
    if g != prev:
        if prev is not None:
            mid = -(i0 + i - 1) / 2
            ax.text(-2.55 if any(AL[aa] for gg, aa in rows if gg == prev) else -0.6, mid, GLAB[prev], ha='left'
                    if any(AL[aa] for gg, aa in rows if gg == prev) else 'right', va='center', fontsize=6,
                    weight='bold', linespacing=1.1)
            if i < len(rows):
                ax.plot([-2.6, 4.75], [-i + 0.5] * 2, color=RULE, lw=0.6)
        prev, i0 = g, i
ax.text(0, 1.0, 'this cohort\n(HNSC, n = 330)', ha='center', va='bottom', fontsize=6, linespacing=1.1)
for j, n in enumerate(['330', '1,000', '3,000', '6,000']):
    ax.text(j + 1.25, 0.62, n, ha='center', va='bottom', fontsize=6)
ax.plot([0.8, 4.7], [1.18, 1.18], color=INK, lw=0.6)
ax.text(2.75, 1.25, 'pan-cancer expression: training patients', ha='center', va='bottom', fontsize=6)
ax.set_xlim(-2.65, 4.8)
ax.set_ylim(-len(rows) + 0.4, 1.9)
ax.axis('off')
cax = fig.add_axes([0.60, 0.075, 0.33, 0.016])
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, cax=cax, orientation='horizontal', ticks=[-0.1, 0, 0.1, 0.2, 0.3])
cb.ax.set_xticklabels(['−0.1', '0', '0.1', '0.2', '0.3'], fontsize=5.5)
cb.outline.set_linewidth(0.4)
cb.set_label('gain over shuffled network, C-index', fontsize=5.6)
fig.text(0.05, 0.07, '✓ helps: gain ≥ 0.02 in ≥ 80% of simulations   ~ partly   ✗ no help\n'
         'hatched: not run', fontsize=5.4, color=MID, linespacing=1.3, va='center', family='DejaVu Sans')
fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.13)
ax.set_title(' ', loc='left')
ax.msg = 'A network prior helped only when the model could find the relevant genes'
box_panels(fig, axes=[ax], relayout=False)
fig.savefig(FIG / 'fig_boundary.pdf')
fig.savefig(FIG / 'fig_boundary.png')
plt.close(fig)
print('written fig_boundary')

# =============================================================== Fig 6: attributions vs degree (fig4_attribution_degree)
A = pd.read_csv(O / 'interpret_rev1' / 'mean_attributions.csv', index_col=0)
deg = pd.read_csv(O / 'interpret' / 'gene_degree.csv', index_col=0).degree.reindex(A.index)
Q2 = pd.read_csv(O / 'interpret_rev1' / 'attribution_summary.csv').set_index('variant')
fig, axes = plt.subplots(1, 4, figsize=(5.0, 2.25), sharey=False)
edges = np.array([1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 600])
for ax, m, ttl in zip(axes, ['gcn_string', 'gcn_empty', 'sage_string', 'gat_string'],
                      ['GCN, STRING', 'GCN, no network', 'SAGE, STRING', 'GAT, STRING']):
    x = (deg + 1).to_numpy()
    v = A[m].to_numpy() * 1e3
    c = NONE if 'empty' in m else BIO
    ax.scatter(x * np.exp(np.random.default_rng(1).uniform(-0.12, 0.12, len(x))), v, s=1.4, color=c, alpha=0.35,
               lw=0)
    cen, med, q1, q3 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x >= lo) & (x < hi)
        if sel.sum() >= 15:
            cen.append(np.sqrt(lo * hi) if lo > 1 else 1)
            med.append(np.median(v[sel]))
            q1.append(np.percentile(v[sel], 25))
            q3.append(np.percentile(v[sel], 75))
    ax.fill_between(cen, q1, q3, color=INK, alpha=0.12, lw=0)
    ax.plot(cen, med, color=INK, lw=1.3, marker='o', ms=2.2)
    ax.set_xscale('log')
    ax.set_xlabel('links per gene + 1')
    ax.set_ylim(0, np.percentile(v, 99.5) * 1.15)
    rho = Q2.loc[m, 'rho_degree']
    ax.text(0.97, 0.97, f'ρ = {rho:.2f}'.replace('-', '−'), transform=ax.transAxes, ha='right', va='top',
            fontsize=6, weight='bold')
    if m in Q2.index and 'empty' not in m:
        ax.text(0.97, 0.86, f'{int(Q2.loc[m, "top100_isolated"])} of top 100\nhave no links', transform=ax.transAxes,
                ha='right', va='top', fontsize=5.2, color=MID, linespacing=1.1,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.2))
    ax.set_title(ttl, fontsize=6.5, loc='center')
axes[0].set_ylabel('Mean |attribution| (×10$^{-3}$)')
handles = [Line2D([], [], color=INK, lw=1.3, marker='o', ms=2.2, label='median per degree bin'),
           Rectangle((0, 0), 1, 1, fc=INK, alpha=0.12, label='interquartile range')]
fig.legend(handles=handles, frameon=False, loc='lower center', ncol=2, fontsize=5.6, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
box_panels(fig, relayout=False)
fig.savefig(FIG / 'fig4_attribution_degree.pdf')
fig.savefig(FIG / 'fig4_attribution_degree.png')
plt.close(fig)
print('written fig4_attribution_degree')

# =============================================================== Fig S1: KM curves with numbers at risk (figS1_km)
expr, clin = load_processed()
Sp = pd.read_csv(PROC / 'splits.csv')
test = Sp[Sp.set == 'test'].patient.tolist()
t_te, e_te = clin.loc[test, 'pfi_time'].to_numpy(float) / 365.25, clin.loc[test, 'pfi'].to_numpy(int)
risks = pd.read_csv(O / 'test' / 'test_risks.csv', index_col=0)
fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.25), sharey=True)
for ax, m, ttl in zip(axes, ['gcn_string', 'gcn_shuffled', 'gcn_empty'],
                      ['GCN, STRING network', 'GCN, shuffled network', 'GCN, no network']):
    r = risks.loc[test, m].to_numpy() if set(test) <= set(risks.index) else risks[m].to_numpy()
    hi = r > np.median(r)
    for grp, col, lab in [(~hi, BIO if 'empty' not in m else MID, 'lower risk'), (hi, SHUF, 'higher risk')]:
        km = KaplanMeierFitter().fit(t_te[grp], e_te[grp])
        sf = km.survival_function_.iloc[:, 0]
        ax.step(sf.index, sf.values, where='post', color=col, lw=1.2)
        end = sf[sf.index <= 5].iloc[-1]
        ax.text(5.08, end, lab, fontsize=5.4, color=col, va='center')
        for j, tt in enumerate([0, 1, 2, 3, 4, 5]):
            ax.text(tt, -0.30 - (0.1 if lab == 'higher risk' else 0), str(int((t_te[grp] >= tt).sum())),
                    fontsize=5.2, ha='center', color=col, transform=ax.get_xaxis_transform() if False else ax.transData)
    p = logrank_test(t_te[hi], t_te[~hi], e_te[hi], e_te[~hi]).p_value
    ax.set_title(ttl, fontsize=6.5)
    ax.text(0.04, 0.05, f'log-rank p = {pf(p)}', transform=ax.transAxes, fontsize=5.6)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(6))
    ax.set_xlabel('Years', labelpad=1)
axes[0].set_ylabel('Progression-free probability')
axes[0].text(-0.9, -0.30, 'at risk', fontsize=5.2, color=MID, ha='right', transform=axes[0].transData)
fig.subplots_adjust(left=0.105, right=0.91, wspace=0.42, bottom=0.30, top=0.88)
box_panels(fig, relayout=False)
fig.savefig(FIG / 'figS1_km.pdf')
fig.savefig(FIG / 'figS1_km.png')
plt.close(fig)
print('written figS1_km')

# =============================================================== Fig S3: performance of every model (fig2_performance)
cv = pd.read_csv(O / 'cv' / 'main' / 'fold_cindex.csv')
tm = pd.read_csv(O / 'test' / 'test_metrics.csv')
LABEL = {'clin_cox': 'Clinical Cox', 'clin_cox_path': 'Clinical + pathologic Cox', 'lasso_genes': 'Cox-LASSO, genes',
         'lasso_clin_genes': 'Cox-LASSO, clinical + genes', 'ridge': 'Ridge Cox, genes', 'rsf': 'Random survival forest',
         'mlp': 'Dense neural network', 'lapcox_shuffled': 'shuffled', 'lapcox_string': 'STRING',
         'eplasso_shuffled': 'shuffled', 'eplasso_string': 'STRING', 'gcn_empty': 'no network',
         'gcn_shuffled': 'shuffled', 'gcn_string': 'STRING', 'gcn_reactome': 'Reactome', 'gat_empty': 'no network',
         'gat_shuffled': 'shuffled', 'gat_string': 'STRING', 'gcnpool_empty': 'no network',
         'gcnpool_shuffled': 'shuffled', 'gcnpool_string': 'STRING'}
FAMS = [('Clinical models', ['clin_cox', 'clin_cox_path']),
        ('Gene models without a network', ['lasso_genes', 'lasso_clin_genes', 'ridge', 'rsf', 'mlp']),
        ('Laplacian Cox', ['lapcox_string', 'lapcox_shuffled']), ('Edge-product Cox', ['eplasso_string', 'eplasso_shuffled']),
        ('GCN', ['gcn_string', 'gcn_reactome', 'gcn_shuffled', 'gcn_empty']),
        ('GAT', ['gat_string', 'gat_shuffled', 'gat_empty']),
        ('GCN pooled', ['gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty'])]
fig, ax = plt.subplots(figsize=(5.0, 4.9))
y, yt, yl = 0, [], []
ref = cv[cv.model == 'clin_cox_path'].cindex.mean()
for fam, ms in FAMS:
    y -= 1.0
    ax.text(0.305, y + 0.05, fam, fontsize=6.0, weight='bold', va='center', ha='left')
    for m in ms:
        if m not in set(cv.model):
            continue
        y -= 1
        v = cv[cv.model == m].cindex
        c = INK if fam.startswith(('Clinical', 'Gene models')) else cond_color(m)
        ax.plot([v.quantile(0.25), v.quantile(0.75)], [y, y], color=c, lw=3.0, alpha=0.3, solid_capstyle='butt')
        ax.plot([v.min(), v.max()], [y, y], color=c, lw=0.5, alpha=0.6)
        dot(ax, [v.mean()], [y], c, hollow=(c == NONE), s=16)
        tv = tm[(tm.model == m) & (tm.metric == 'harrell')].value
        if len(tv):
            ax.scatter([tv.iloc[0]], [y], marker='D', s=12, facecolors='white', edgecolors=INK, linewidths=0.7,
                       zorder=5)
        ax.text(0.79, y, f'{v.mean():.3f}', fontsize=5.6, va='center', ha='right')
        yt.append(y)
        yl.append(LABEL[m])
ax.axvline(ref, color=BIO, lw=0.7, ls='--', zorder=0)
ax.text(ref, 0.6, f'clinical + pathologic\n{ref:.3f}', fontsize=5.4, color=BIO, ha='center', va='bottom',
        linespacing=1.1)
ax.axvline(0.5, color=MID, lw=0.5, ls=':')
ax.text(0.5, y - 1.0, 'chance', fontsize=5.2, color=MID, ha='center', va='top')
ax.text(0.79, 0.6, 'CV mean', fontsize=5.4, color=MID, ha='right', va='bottom')
ax.set_yticks(yt)
ax.set_yticklabels(yl)
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.set_xlim(0.30, 0.80)
ax.set_ylim(y - 1.6, 1.6)
ax.set_xlabel('Harrell C-index')
handles = [Line2D([], [], color=INK, marker='o', ls='', ms=4, label='CV mean'),
           Line2D([], [], color=INK, lw=3, alpha=0.3, label='CV interquartile range'),
           Line2D([], [], color=INK, lw=0.5, label='CV range (25 folds)'),
           Line2D([], [], color=INK, marker='D', mfc='white', ls='', ms=3.5, label='held-out test set')]
ax.legend(handles=handles, frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.09), ncol=4, fontsize=5.6)
ax.set_title(' ', loc='left')
ax.msg = 'No gene model beat the clinical and pathologic model'
fig.tight_layout()
save(fig, 'fig2_performance')
