"""Shared figure style: each panel (axes) sits in its own lightly tinted, rounded box, as in Fig. 1."""
from pathlib import Path
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt

# checked with a colour-palette validator (light surface): BIO/SHUF pass lightness, chroma, CVD
# (protan dE 13.9), normal-vision and 3:1 contrast checks; NONE is a deliberate neutral ("absence of a network")
# and is always paired with a second cue (hollow marker or direct label).
BIO, SHUF, NONE = '#009090', '#C4661A', '#8A959B'
INK, MID, RULE, FAINT = '#222222', '#5E6A71', '#C9D1D6', '#E6EAED'
FAM = 'Liberation Sans'


def setup():
    for f in Path('/usr/share/fonts/truetype/liberation').glob('LiberationSans-*.ttf'):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({'font.family': FAM, 'font.size': 6.5, 'axes.titlesize': 7, 'axes.labelsize': 6.5,
                         'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#555555', 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.color': '#444444',
                         'ytick.color': '#444444', 'savefig.dpi': 400, 'pdf.fonttype': 42,
                         'mathtext.fontset': 'custom', 'mathtext.rm': FAM, 'mathtext.it': f'{FAM}:italic'})

# same five tints and borders as Fig. 1 (s21): pale blue, teal, lavender, sand, sage
TINTS = [('#EDF2F7', '#C9D6E3'), ('#E8F3F2', '#BFDCD9'), ('#F1EEF6', '#D3CBE2'), ('#F7F2EA', '#E3D6C1'),
         ('#EEF3EC', '#CCDAC7')]


def box_panels(fig, axes=None, pad=0.012, gap=0.008, relayout=True, tints=None, w_pad=3.6, h_pad=1.6):
    """Draw one tinted box behind each axes, covering its labels, titles and legends.

    Boxes in the same row share their top and bottom; neighbouring boxes are split halfway between the panels
    so that they never overlap. A figure with a single panel gets one box over the whole figure.
    relayout re-runs tight_layout with extra padding; pass False for figures laid out with subplots_adjust.
    """
    axes = list(fig.axes if axes is None else axes)
    W, H = fig.get_size_inches()
    ar = W / H
    tints = tints or TINTS
    if relayout:
        fig.tight_layout(pad=1.0, w_pad=w_pad, h_pad=h_pad)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    if len(axes) == 1:
        boxes = [[0.004, 0.004 * ar, 0.996, 1 - 0.004 * ar]]
    else:
        full = [ax.get_tightbbox(r).transformed(inv) for ax in axes]
        core = [ax.get_tightbbox(r, bbox_extra_artists=[]).transformed(inv) for ax in axes]
        boxes = [[b.x0 - pad, b.y0 - pad * ar, b.x1 + pad, b.y1 + pad * ar] for b in full]
        # rows: panels whose core boxes overlap vertically
        order = sorted(range(len(axes)), key=lambda i: -core[i].y1)
        rows = []
        for i in order:
            for row in rows:
                if min(core[i].y1, core[row[0]].y1) > max(core[i].y0, core[row[0]].y0):
                    row.append(i)
                    break
            else:
                rows.append([i])
        for row in rows:
            y0 = min(boxes[i][1] for i in row)
            y1 = max(boxes[i][3] for i in row)
            row.sort(key=lambda i: core[i].x0)
            for i in row:
                boxes[i][1], boxes[i][3] = y0, y1
            for a, b in zip(row[:-1], row[1:]):
                if boxes[a][2] + gap > boxes[b][0]:
                    mid = (core[a].x1 + core[b].x0) / 2
                    boxes[a][2], boxes[b][0] = mid - gap / 2, mid + gap / 2
        if len(rows) > 1 and all(len(r) == 1 for r in rows):  # a single column of stacked panels: same width
            x0c, x1c = min(bx[0] for bx in boxes), max(bx[2] for bx in boxes)
            for bx in boxes:
                bx[0], bx[2] = x0c, x1c
        for bx in boxes:
            bx[0], bx[1] = max(bx[0], 0.004), max(bx[1], 0.004 * ar)
            bx[2], bx[3] = min(bx[2], 0.996), min(bx[3], 1 - 0.004 * ar)
    for k, (ax, (x0, y0, x1, y1)) in enumerate(zip(axes, boxes)):
        fc, ec = tints[k % len(tints)]
        fig.add_artist(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure,
                                      boxstyle='round,pad=0,rounding_size=0.012', mutation_aspect=ar, fc=fc,
                                      ec=ec, lw=0.6, zorder=-10))
        ax.set_facecolor('none')
        lt = ax._left_title
        msg = getattr(ax, 'msg', None)                     # optional one-line message title for the panel
        if len(lt.get_text().strip()) == 1:                # panel letter: move it to the box's top-left corner
            fig.text(x0 + 0.012, y1 - 0.012 * ar, lt.get_text(), fontsize=lt.get_fontsize() + 1, fontweight='bold',
                     ha='left', va='top', color='#222222')
            lt.set_text('')
            if msg:
                fig.text(x0 + 0.042, y1 - 0.0135 * ar, msg, fontsize=6.8, fontweight='bold', ha='left', va='top',
                         color='#222222')
        elif msg:
            fig.text(x0 + 0.012, y1 - 0.0135 * ar, msg, fontsize=6.8, fontweight='bold', ha='left', va='top',
                     color='#222222')
    fig.patch.set_facecolor('white')
