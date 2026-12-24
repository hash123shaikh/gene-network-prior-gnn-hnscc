"""Step 21: study-design figure (Fig. 1), drawn from code (version 5, simplified: no equations or matrices).

a  cohort as a data matrix (expression, clinical/pathologic strip, per-patient PFI) with the development/test split
b  the network prior and its controls as adjacency matrices of one real 12-gene graph, its degree-preserving
   double-edge-swap copy and the empty graph, with their degree sequences
c  the model written as its equations (as implemented in hgg.models.GeneGNN) and the comparators
d  design matrix: which network conditions enter each analysis
e  boundary conditions as a decision tree; every number is read from outputs/boundary/cells.csv and
   results/tables/numbers_boundary.tex (written by s19), none is typed by hand
Earlier versions: s21_architecture_v1.py, s21_architecture_v2.py (figures/fig1_architecture_v1.*, _v2.*).
"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / 'results' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
for f in Path('/usr/share/fonts/truetype/liberation').glob('LiberationSans-*.ttf'):
    font_manager.fontManager.addfont(str(f))
FAM = 'Liberation Sans'
plt.rcParams.update({'font.family': FAM, 'font.size': 6.2, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                     'mathtext.rm': FAM, 'mathtext.it': f'{FAM}:italic', 'mathtext.bf': f'{FAM}:bold'})
TEAL, ORANGE, GREY, INK, MID, RULE = '#009090', '#C4661A', '#8A959B', '#222222', '#666666', '#D0D0D0'
EXPR = LinearSegmentedColormap.from_list('e', ['#3B6E9C', '#F4F4F4', '#B5523B'])

# ---------------------------------------------------------------- numbers from s19 outputs
C = pd.read_csv(ROOT / 'outputs' / 'boundary' / 'cells.csv')
NB = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*?)\}\n', (ROOT / 'results' / 'tables' /
                                                          'numbers_boundary.tex').read_text()))


def uni(s):
    return s.replace('$+$', '+').replace('$-$', '\u2212')


def f2(x):
    return f'{x:+.2f}'.replace('-', '\u2212')


col = C.col.astype(str)
big = col.isin(['1000', '3000', '6000'])
mod_light_big = C[(C.group == 'GNN, 30 module genes, light reg.') & big].gain
ep_big = C[(C.group == 'Edge-product Cox, 2,000 genes') & big].gain
all_genes = C[C.group.str.startswith('GNN, 2,000 genes')]
exc = all_genes[all_genes.verdict == 'helps']
rest = all_genes[all_genes.verdict != 'helps']

W, H = 183.0, 120.0                                   # millimetres
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')
rng = np.random.default_rng(11)


def T(x, y, s, size=6.2, color=INK, ha='left', va='center', **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def panel(x, y, letter, title):
    T(x, y, letter, size=8.5, weight='bold')
    T(x + 4.2, y, title, size=7.0, weight='bold')


def line(xs, ys, color=INK, lw=0.5, **kw):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle='butt', **kw)


def arrow(x0, y0, x1, y1, color=INK, lw=0.5, ms=4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


# ================================================================ panel boxes (light tints, one shade per panel)
BOXES = [((0.8, 60.6, 60.6, 119.4), '#EDF2F7', '#C9D6E3'),     # a  pale blue
         ((61.4, 60.6, 120.6, 119.4), '#E8F3F2', '#BFDCD9'),   # b  pale teal
         ((121.2, 60.6, 182.4, 119.4), '#F1EEF6', '#D3CBE2'),  # c  pale lavender
         ((0.8, 0.8, 84.4, 59.4), '#F7F2EA', '#E3D6C1'),       # d  pale sand
         ((85.2, 0.8, 182.4, 59.4), '#EEF3EC', '#CCDAC7')]     # e  pale sage
for (x0_, y0_, x1_, y1_), fc_, ec_ in BOXES:
    ax.add_patch(FancyBboxPatch((x0_, y0_), x1_ - x0_, y1_ - y0_, boxstyle='round,pad=0,rounding_size=1.6',
                                fc=fc_, ec=ec_, lw=0.6, zorder=0))

# ================================================================ a  data
panel(2.6, 116, 'a', 'Data')
n_show, n_gene = 40, 26
y_top, rh = 104.0, 0.85
gx0, gx1 = 12.0, 35.0
Z = rng.normal(size=(n_show, n_gene))
Z[:, :8] += np.linspace(-1, 1, n_show)[:, None] * 0.9
ax.imshow(Z, cmap=EXPR, vmin=-2.5, vmax=2.5, extent=(gx0, gx1, y_top - n_show * rh, y_top), aspect='auto',
          interpolation='nearest')
T((gx0 + gx1) / 2, y_top + 2.6, 'gene expression\n(2,000 genes)', size=5.6, ha='center', linespacing=1.1)
cx0 = 36.2
cat = rng.integers(0, 3, size=(n_show, 6))
ax.imshow(cat, cmap=ListedColormap(['#E6E6E6', '#B8B8B8', '#7A7A7A']), extent=(cx0, cx0 + 6.0, y_top - n_show * rh,
          y_top), aspect='auto', interpolation='nearest')
T(cx0 + 3.0, y_top + 2.6, 'clinical\ndata', size=5.6, ha='center', linespacing=1.1)
sx0 = 44.0
times = rng.exponential(0.45, n_show).clip(0.05, 1.0)
events = rng.random(n_show) < 0.38
for i in range(n_show):
    yy = y_top - (i + 0.5) * rh
    line([sx0, sx0 + 12.5 * times[i]], [yy, yy], color='#9A9A9A', lw=0.55)
    if events[i]:
        ax.scatter([sx0 + 12.5 * times[i]], [yy], s=1.8, color=INK, zorder=3, lw=0)
T(sx0 + 6.2, y_top + 2.6, 'follow-up\n(● progressed)', size=5.6, ha='center', linespacing=1.1)
n_dev = int(round(n_show * 0.8))
y_split = y_top - n_dev * rh
ax.add_patch(Rectangle((9.6, y_split + 0.2), 1.3, y_top - y_split - 0.2, fc=INK, ec='none'))
ax.add_patch(Rectangle((9.6, y_top - n_show * rh), 1.3, y_split - (y_top - n_show * rh) - 0.2, fc=ORANGE, ec='none'))
T(7.6, (y_top + y_split) / 2, 'development set, 415 patients', size=5.3, ha='center', rotation=90)
T(7.6, (y_split + y_top - n_show * rh) / 2, 'test, 104', size=5.3, ha='center', rotation=90, color=ORANGE)
T(3.4, (y_top + y_top - n_show * rh) / 2, 'one row = one patient', size=5.0, ha='center', rotation=90, color=MID)
T(2.6, 65.6, '519 patients with head and neck cancer (TCGA), 197 progressed.\nModels were built on the development set\n'
  'and checked on the test set.', size=5.2, linespacing=1.2, color=MID)

# ================================================================ b  network and its controls
panel(63.0, 116, 'b', 'Gene network and its controls')
G = nx.Graph()
G.add_edges_from([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (3, 5), (1, 4),
                  (6, 7), (7, 8), (6, 8), (8, 9), (9, 10), (10, 11), (9, 11), (7, 10), (5, 6)])
Gs = G.copy()
nx.double_edge_swap(Gs, nswap=10 * G.number_of_edges(), max_tries=10 ** 5, seed=5)
assert dict(G.degree()) == dict(Gs.degree())          # every gene keeps its number of links
G0 = nx.Graph()
G0.add_nodes_from(G.nodes())
ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
hexa = np.c_[np.cos(ang), np.sin(ang)] * 0.42
P = np.vstack([hexa + [-0.52, 0.0], hexa[[3, 4, 5, 0, 1, 2]] + [0.52, 0.0]])
P = P / np.abs(P).max()
FOCUS = 2                                              # the circled gene
conds = [(G, TEAL, 'Biological network', 'known links between genes\n(STRING, Reactome)'),
         (Gs, ORANGE, 'Shuffled network', 'same number of links per gene,\nbut random partners'),
         (G0, GREY, 'No network', 'the same genes, no links')]
for k, (g, c, lab, sub) in enumerate(conds):
    yc = 100.0 - k * 13.5
    xc = 76.0
    for u, v in g.edges():
        hl = FOCUS in (u, v)
        line([xc + 8.5 * P[u, 0], xc + 8.5 * P[v, 0]], [yc + 8.5 * P[u, 1], yc + 8.5 * P[v, 1]], color=c,
             lw=1.3 if hl else 0.6, alpha=1 if hl else 0.75)
    ax.scatter(xc + 8.5 * P[:, 0], yc + 8.5 * P[:, 1], s=11, color=c, zorder=3, edgecolors='white', linewidths=0.5)
    ax.add_patch(Circle((xc + 8.5 * P[FOCUS, 0], yc + 8.5 * P[FOCUS, 1]), 1.35, fc='none', ec=INK, lw=0.6, zorder=4))
    T(89.0, yc + 2.6, lab, size=6.4, color=c, weight='bold')
    T(89.0, yc - 0.6, sub, size=5.6, color=MID, linespacing=1.15)
    T(89.0, yc - 4.4, f'circled gene: {g.degree(FOCUS)} links', size=5.4, color=INK)
T(63.0, 63.6, 'Every model is trained three times, once with each version.', size=5.6, color=INK)

# ================================================================ c  model (pictorial)
panel(123.0, 116, 'c', 'Graph neural network')
T(123.0, 108.0, 'Each patient becomes one graph:\ngenes are points, coloured by expression.', size=5.6, linespacing=1.15,
  color=MID)
expr = rng.uniform(0, 1, 12)
BL = LinearSegmentedColormap.from_list('bl', ['#DCE8F2', '#2F6EA6', '#123A63'])
HUB = 1


def patient_graph(xc, yc, vals, sc=7.0, inflow=False, ring=False):
    for u, v in G.edges():
        hl = inflow and HUB in (u, v)
        line([xc + sc * P[u, 0], xc + sc * P[v, 0]], [yc + sc * P[u, 1], yc + sc * P[v, 1]],
             color=TEAL if hl else '#C2CBD0', lw=1.0 if hl else 0.6)
    if inflow:
        for m in G.neighbors(HUB):
            p0 = np.array([xc + sc * P[m, 0], yc + sc * P[m, 1]])
            p1 = np.array([xc + sc * P[HUB, 0], yc + sc * P[HUB, 1]])
            arrow(*(p0 + 0.12 * (p1 - p0)), *(p0 + 0.66 * (p1 - p0)), color=TEAL, lw=0.9, ms=6)
    ax.scatter(xc + sc * P[:, 0], yc + sc * P[:, 1], s=13, c=[BL(0.1 + 0.9 * v) for v in vals], zorder=3,
               edgecolors='white', linewidths=0.5)
    if ring:
        ax.add_patch(Circle((xc + sc * P[HUB, 0], yc + sc * P[HUB, 1]), 1.25, fc='none', ec=TEAL, lw=0.7, zorder=4))


smooth = expr.copy()
smooth[HUB] = np.mean([expr[HUB]] + [expr[m] for m in G.neighbors(HUB)])
patient_graph(132.0, 96.0, expr, inflow=True, ring=True)
patient_graph(160.0, 96.0, smooth, ring=True)
arrow(140.5, 96.0, 151.5, 96.0, lw=0.6, ms=5)
T(146.0, 100.0, 'repeated\ntwice', size=5.3, ha='center', color=MID, linespacing=1.1)
arrow(168.5, 96.0, 173.0, 96.0, lw=0.6, ms=5)
ax.add_patch(Circle((177.0, 96.0), 3.0, fc=INK, ec='none', zorder=3))
T(177.0, 96.0, 'risk', size=5.8, ha='center', color='white', weight='bold')
T(133.6, 87.0, 'a gene collects information\nfrom its linked genes', size=5.2, ha='center', color=INK, linespacing=1.15)
T(160.0, 87.0, 'its value now reflects\nits neighbours', size=5.2, ha='center', color=INK, linespacing=1.15)
T(176.6, 90.8, 'risk of\nprogression', size=4.8, ha='center', color=MID, linespacing=1.1)
line([123, 181], [82.0, 82.0], color='#D3CBE2', lw=0.5)
T(123.0, 79.0, 'Four versions: GCN, GAT, SAGE and pooled GCN.', size=5.8)
T(123.0, 75.4, 'Same genes, patients and settings in every run;', size=5.8)
T(123.0, 72.6, 'only the network from b changes.', size=5.8)
T(123.0, 69.4, 'Compared with: clinical models, Cox-LASSO, ridge Cox,\nrandom survival forest, neural network, '
  'and two linear\nmodels that use the network.', size=5.4, color=MID, linespacing=1.2, va='top')

# ================================================================ d  tests
panel(2.6, 55.0, 'd', 'Tests')
T(3.0, 49.6, 'Test', size=5.4, color=MID, weight='bold')
T(44.0, 49.6, 'Question it answers', size=5.4, color=MID, weight='bold')
line([3, 81], [47.9, 47.9], color=INK, lw=0.5)
rows = [('Real patients', 'Does the real network predict better\nthan the shuffled one, or no network?'),
        ('17 other settings', 'Does the answer depend on our choices\n(gene number, link threshold, model)?'),
        ('50 real vs 50 random networks', 'Is any difference larger than\nrun-to-run noise?'),
        ('Network swapped after training', 'Do the trained models use\nthe network at all?'),
        ('Simulated outcomes', 'Could the models find a benefit\nif one existed?')]
for i, (lab, q) in enumerate(rows):
    yy = 43.6 - i * 7.6
    T(3.0, yy, f'{i + 1}', size=5.8, color=TEAL, weight='bold')
    T(6.0, yy, lab, size=5.9, weight='bold')
    T(44.0, yy, q, size=5.4, linespacing=1.15)
    line([3, 81], [yy - 3.8, yy - 3.8], color='#E3E3E3', lw=0.4)

# ================================================================ e  boundary conditions (decision tree)
panel(88, 55.0, 'e', 'When does the gene network help?')
T(88.0, 50.2, 'from the simulations; gain = increase in C-index with the real network over the shuffled one', size=5.3,
  color=MID)
qx0, qx1 = 88.0, 127.0
lx0 = 135.0


def qbox(y, s):
    ax.add_patch(Rectangle((qx0, y - 3.4), qx1 - qx0, 6.8, fc='white', ec=INK, lw=0.5))
    T(qx0 + 1.4, y, s, size=5.9, linespacing=1.15)


def leaf(x, y, head, body, c):
    ax.add_patch(Rectangle((x, y - 3.4), 1.1, 6.8, fc=c, ec='none'))
    T(x + 2.2, y + 2.0, head, size=6.0, weight='bold', color=c)
    T(x + 2.2, y + 0.2, body, size=5.4, color=INK, va='top', linespacing=1.15)


ys = [42.0, 30.0, 18.0]
qs = ['Does risk depend on pairs\nof linked genes?', 'Can the model find the few\nrelevant genes?',
      'Enough patients (1,000 or\nmore) and gentle training?']
for y, q in zip(ys, qs):
    qbox(y, q)
    arrow(qx1, y, lx0 - 0.6, y, lw=0.5, ms=3.5)
    T((qx1 + lx0) / 2, y + 1.3, 'no', size=5.3, color=MID, ha='center', style='italic')
for y0, y1 in zip(ys[:-1], ys[1:]):
    arrow(qx0 + 6.0, y0 - 3.4, qx0 + 6.0, y1 + 3.4, lw=0.5, ms=3.5)
    T(qx0 + 7.3, (y0 + y1) / 2, 'yes', size=5.3, color=MID, style='italic')
arrow(qx0 + 6.0, ys[-1] - 3.4, qx0 + 6.0, 10.0, lw=0.5, ms=3.5)
T(qx0 + 7.3, 12.2, 'yes', size=5.3, color=MID, style='italic')
leaf(lx0, ys[0], 'No gain', 'a simple sum of genes works as well', GREY)
leaf(lx0, ys[1], 'No gain', 'the GNNs miss them among 2,000 genes\n(one exception: SAGE with 6,000 patients)'
     if len(exc) == 1 else 'the GNNs miss them among 2,000 genes', GREY)
leaf(lx0, ys[2], 'Small or unreliable gain', 'with about 330 patients, as in this cohort', ORANGE)
leaf(qx0, 6.4, 'Clear gain', f'{f2(min(ep_big.min(), mod_light_big.min()))} to '
     f'{f2(max(ep_big.max(), mod_light_big.max()))} in C-index', TEAL)
T(lx0, 6.4, 'On the real data, the trained GNNs gave the\nsame predictions with or without the network.',
  size=5.4, color=MID, linespacing=1.2)

fig.savefig(FIG / 'fig1_architecture.pdf')
fig.savefig(FIG / 'fig1_architecture.png', dpi=450)
print('written', FIG / 'fig1_architecture.pdf')
