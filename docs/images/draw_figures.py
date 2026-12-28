#!/usr/bin/env python3
"""Draw the README pictures as SVG, each in a light and a dark version: the opening, one gene in two networks, the patient
flow and the study workflow. The medical drawings are free ones, credited in drawings/README.md. Every result is read from tables/, outputs/ or figure_data.json (written by prepare_figure_data.py).

Run:  python docs/images/draw_figures.py     (needs pandas)
"""
import base64
import json
import math
import random
import re
from html import escape
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = json.loads((OUT / "figure_data.json").read_text())
FLOW = DATA["flow"]
# Colors of code/hgg/figstyle.py, and lighter versions for the dark background.
THEMES = {
    "light": dict(bg="#ffffff", line="#c9ced4", ink="#1f2328", soft="#57606a", bio="#009090", shuf="#C4661A",
                  none="#8A959B", on="#ffffff"),
    "dark": dict(bg="#0d1117", line="#3d444d", ink="#e6edf3", soft="#a5adb7", bio="#00B0B0", shuf="#E28C46",
                 none="#8b959e", on="#0d1117"),
}


def signed(v, digits=3):
    return f"{v:+.{digits}f}".replace("-", "−")


class Art:
    def __init__(self, theme, w, h, title, desc):
        self.t, self.w, self.h, self.title, self.desc, self.parts = THEMES[theme], w, h, title, desc, []
        self.box(0, 0, w, h, self.t["bg"])

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=18, fill=None, weight=400, anchor="start"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                 f'fill="{fill or self.t["ink"]}">{escape(s)}</text>')

    def box(self, x, y, w, h, fill, opacity=1.0):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" fill-opacity="{opacity}"/>')

    def line(self, x1, y1, x2, y2, stroke=None, width=1.5, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke or self.t["ink"]}" '
                 f'stroke-width="{width}"{d}/>')

    def dot(self, x, y, r, fill):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{self.t["bg"]}" stroke-width="1.5"/>')

    def arrow(self, x1, y1, x2, y2):
        self.line(x1, y1, x2, y2, self.t["soft"])
        a = math.atan2(y2 - y1, x2 - x1)
        pts = " ".join(f"{x2 + 9 * math.cos(a + d):.1f},{y2 + 9 * math.sin(a + d):.1f}" for d in (0, 2.2, -2.2))
        self.add(f'<polygon points="{pts}" fill="{self.t["soft"]}"/>')

    def drawing(self, x, y, w, h, name, color=None):
        """A drawing from drawings/, fitted into the box; `color` repaints the patient silhouette."""
        s = (OUT / "drawings" / f"{name}.svg").read_text(encoding="utf-8")
        if color:
            s = re.sub(r"stop-color(=\"|:)#?[0-9a-fA-F]+", lambda m: f"stop-color{m[1]}{color}", s)
        data = base64.b64encode(s.encode()).decode()
        self.add(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="data:image/svg+xml;base64,{data}"/>')

    def panel(self, y, letter, title, script=""):
        self.text(12, y, letter, 25, weight=700)
        self.text(44, y, title, 21, weight=700)
        if script:
            self.text(868, y, script, 16, self.t["soft"], anchor="end")

    def save(self, name):
        (OUT / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
            f'font-family="Helvetica,Arial,sans-serif" role="img" aria-labelledby="t d">\n<title id="t">{escape(self.title)}'
            f'</title>\n<desc id="d">{escape(self.desc)}</desc>\n' + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8")


# ------------------------------------------------------------------ opening
def opening(theme):
    c = pd.read_csv(ROOT / "tables/T6_cohort.csv").set_index("characteristic")
    site = {k: sum(int(str(v).split(" ")[0]) for v in c.loc[f"Primary site: {k}"]) for k in ("oral cavity", "larynx", "oropharynx", "other")}
    perf = pd.read_csv(ROOT / "tables/T2_model_performance.csv").set_index("model").cv_mean
    scores = [("real", perf["GCN, STRING"], "bio"), ("shuffled", perf["GCN, shuffled"], "shuf"),
              ("none", perf["GCN, no network"], "none")]
    a = Art(theme, 880, 690, "From a tumour to the question of this study",
            "1, the cancer starts in the mouth, throat or voice box. 2, cells of the squamous lining become a tumour. 3, "
            "sequencing measures how active each gene is. 4, a network links genes that work together. 5, a graph neural "
            "network predicts who has a higher risk. 6, the C-index is nearly the same with the real network, a shuffled "
            "one and no network.")
    t = a.t
    X, Y = (12, 312, 612), (0, 350)
    heads = (("1", "The cancer starts here", "in the mouth, throat or voice box"),
             ("2", "Healthy lining, then tumour", "squamous cells grow out of control"),
             ("3", "Which genes are active?", "sequencing the RNA of the tumour"),
             ("4", "Genes work in networks", "known links around the gene KRT14"),
             ("5", "A model predicts the risk", "a graph neural network ranks patients"),
             ("6", "Did the network help?", "score with each kind of network"))
    for i, (n, head, sub) in enumerate(heads):
        x, y = X[i % 3], Y[i // 3]
        a.text(x, y + 30, n, 22, t["bio"], 700)
        a.text(x + 22, y + 30, head, 18, weight=700)
        a.text(x + 22, y + 53, sub, 15, t["soft"])
    for y in (190, 540):
        a.arrow(277, y, 293, y)
        a.arrow(577, y, 593, y)
    a.line(12, 341, 868, 341, t["line"])

    a.drawing(22, 78, 118, 178, "mouth")
    a.drawing(160, 78, 95, 178, "larynx")
    a.text(81, 282, "mouth", 16, weight=700, anchor="middle")
    a.text(81, 303, f"{site['oral cavity']} patients", 15, t["soft"], anchor="middle")
    a.text(207, 282, "voice box", 16, weight=700, anchor="middle")
    a.text(207, 303, f"{site['larynx']} patients", 15, t["soft"], anchor="middle")
    a.text(140, 325, f"also throat ({site['oropharynx']}) and other sites ({site['other']})", 14, t["soft"], anchor="middle")

    a.drawing(322, 78, 122, 94, "squamous-lining")
    a.text(383, 194, "healthy", 16, weight=700, anchor="middle")
    a.arrow(452, 150, 470, 166)
    a.drawing(430, 166, 140, 104, "carcinoma")
    a.text(500, 294, "tumour", 16, weight=700, anchor="middle")

    a.drawing(622, 82, 236, 50, "single-strand")
    a.text(740, 152, "RNA copies of the active genes", 15, t["soft"], anchor="middle")
    a.drawing(665, 160, 150, 128, "sequencer")
    a.text(740, 308, "activity of thousands of genes", 15, t["soft"], anchor="middle")

    links, cx, cy = DATA["links"]["string"], 144, 545
    for i, g in enumerate(links):
        ang = 2 * math.pi * (i + .5) / len(links) - math.pi / 2
        x, y = cx + 74 * math.cos(ang), cy + 98 * math.sin(ang)
        a.line(cx, cy, x, y, t["bio"], 1.8)
        a.dot(x, y, 6, t["bio"])
        right = math.cos(ang) > 0
        a.text(x + (9 if right else -9), y + 5 + 5 * math.sin(ang), g, 13, anchor="start" if right else "end")
    a.add(f'<circle cx="{cx}" cy="{cy}" r="27" fill="{t["bio"]}" stroke="{t["bg"]}" stroke-width="3"/>')
    a.text(cx, cy + 5, DATA["gene"], 14, t["on"], 700, "middle")

    for x, color, word in ((385, t["bio"], "lower risk"), (497, t["shuf"], "higher risk")):
        a.drawing(x - 40, 424, 80, 206, "patient", color)
        a.text(x, 656, word, 16, color, 700, "middle")

    lo, hi, x0, x1 = .5, .7, 690, 850
    px = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    for i, (name, v, k) in enumerate(scores):
        y = 460 + i * 48
        a.text(x0 - 12, y + 6, name, 16, t[k] if k != "none" else t["soft"], 700, "end")
        a.line(x0, y, px(v), y, t[k], 3)
        a.dot(px(v), y, 8, t[k])
        a.text(px(v) + 14, y + 6, f"{v:.3f}", 17, weight=700)
    a.line(x0, 436, x0, 590, t["soft"])
    a.line(x0, 590, x1, 590, t["soft"])
    for v, w in ((.5, "0.5"), (.6, "0.6"), (.7, "0.7")):
        a.line(px(v), 590, px(v), 596, t["soft"])
        a.text(px(v), 613, w, 14, t["soft"], anchor="middle")
    a.text(740, 638, "C-index: 0.5 is a coin toss, 1 is perfect", 14, t["soft"], anchor="middle")
    a.text(740, 665, "No clear difference.", 18, weight=700, anchor="middle")
    a.save(f"opening-{theme}.svg")


# ------------------------------------------------------------------ one gene, two networks
def one_gene(theme):
    gene, links = DATA["gene"], DATA["links"]
    a = Art(theme, 880, 470, f"{gene} in the real and in a shuffled gene network",
            f"In STRING, {gene} is linked to {', '.join(links['string'])}. In a shuffled copy it is linked to "
            f"{', '.join(links['shuffled'])}.")
    t = a.t
    for x0, key, color, head, sub in ((220, "string", t["bio"], "The biological network", "partners known to belong together"),
                                      (660, "shuffled", t["shuf"], "The shuffled network", "the same number of links, random partners")):
        a.text(x0, 30, head, 21, color, 700, "middle")
        a.text(x0, 55, sub, 17, t["soft"], anchor="middle")
        cy, n = 255, len(links[key])
        for i, g in enumerate(links[key]):
            ang = 2 * math.pi * (i + .5) / n - math.pi / 2
            x, y = x0 + 122 * math.cos(ang), cy + 138 * math.sin(ang)
            a.line(x0, cy, x, y, color, 2)
            a.dot(x, y, 7, color)
            c = math.cos(ang)
            anchor = "start" if c > 0 else "end"
            a.text(x + (12 if c > 0 else -12), y + 6 + 8 * math.sin(ang), g, 17, anchor=anchor)
        a.add(f'<circle cx="{x0}" cy="{cy}" r="34" fill="{color}" stroke="{t["bg"]}" stroke-width="3"/>')
        a.text(x0, cy + 6, gene, 17, t["on"], 700, "middle")
        a.text(x0, 452, f"{n} links", 18, weight=700, anchor="middle")
    a.line(440, 80, 440, 430, t["line"])
    a.save(f"one-gene-{theme}.svg")


# ------------------------------------------------------------------ patient flow
def patient_flow(theme):
    f = FLOW
    a = Art(theme, 880, 560, "Patient flow",
            f"{f['samples']} samples; {f['normal']} normal-tissue and {f['metastasis']} metastasis samples removed; "
            f"{f['primary']} primary tumours; {f['primary'] - f['patients']} without follow-up time removed; {f['patients']} "
            f"patients, {f['events']} progressed; {f['dev']} development and {f['test']} test patients.")
    t, x, scale = a.t, 44, 1.0
    bars = [(f["samples"], "tumour and tissue samples", "gene expression, TCGA-HNSC"),
            (f["primary"], "primary tumours", "one per patient"),
            (f["patients"], "patients studied", f"{f['events']} progressed ({f['events'] / f['patients']:.0%})")]
    out = [f"− {f['normal']} normal tissue, {f['metastasis']} metastases",
           f"− {f['primary'] - f['patients']} without a follow-up time"]
    for i, (n, what, more) in enumerate(bars):
        y = 14 + i * 104
        a.box(x, y, n * scale, 46, t["bio"], 1 if i == 2 else .22 + .2 * i)
        ink = t["on"] if i == 2 else t["ink"]
        a.text(x + 14, y + 31, f"{n}", 24, ink, 700)
        a.text(x + 68, y + 30, what, 19, ink)
        a.text(630, y + 30, more, 17, t["soft"])
        if i < 2:
            a.arrow(x + 24, y + 54, x + 24, y + 88)
            a.text(x + 46, y + 80, out[i], 17, t["soft"])
    y, dev = 326, f["dev"] * scale
    a.arrow(x + dev / 2, 276, x + dev / 2, 312)
    a.arrow(x + dev + f["test"] / 2, 276, x + dev + f["test"] / 2, 312)
    a.text(x + dev / 2 + 20, 302, "80%, at random", 17, t["soft"])
    a.text(x + dev + f["test"] / 2 + 20, 302, "20%", 17, t["soft"])
    a.box(x, y, dev - 3, 46, t["bio"])
    a.box(x + dev + 3, y, f["test"], 46, t["shuf"])
    a.text(x + 14, y + 31, str(f["dev"]), 24, t["on"], 700)
    a.text(x + 68, y + 30, f"development ({f['dev_events']} progressed)", 19, t["on"])
    a.text(x + dev + 14, y + 31, str(f["test"]), 24, t["on"], 700)
    a.text(630, y + 20, f"test set ({f['test_events']} progressed)", 17, t["soft"])
    a.text(630, y + 41, "never used to train a model", 17, t["soft"])
    top, cell = 424, dev / 5
    a.arrow(x + dev / 2, 380, x + dev / 2, 408)
    for r in range(5):
        for k in range(5):
            a.box(x + k * cell, top + r * 20, cell - 3, 16, t["bio"], .9 if k == r else .22)
    a.text(630, top + 14, "cross-validation: 5 parts,", 17, t["soft"])
    a.text(630, top + 36, f"train on 4 ({f['dev'] * 4 // 5}), check on 1 ({f['dev'] // 5})", 17, t["soft"])
    a.text(630, top + 58, "repeated 5 times with new parts", 17, t["soft"])
    a.text(630, top + 86, "= 25 scores per model", 18, weight=700)
    a.text(x, 550, "dark: the part being checked", 16, t["soft"])
    a.save(f"patient-flow-{theme}.svg")


# ------------------------------------------------------------------ workflow
def results():
    """Gain over the shuffled network for each question: list of dots, and an interval for the first."""
    t1 = pd.read_csv(ROOT / "tables/T1_network_comparisons.csv").set_index("comparison")
    main = t1.loc["GCN, STRING vs GCN, shuffled"]
    null = pd.read_csv(ROOT / "outputs/null/gcn/null_summary.csv", index_col=0)["value"]
    swap = pd.concat(pd.read_csv(ROOT / f"outputs/graph_swap/{n}.csv") for n in ("graph_swap", "graph_swap_rev11"))
    swap = swap.groupby("model")[["c_string", "c_shuffled"]].mean()
    cells = pd.read_csv(ROOT / "tables/T5_boundary_map_cells.csv")
    n = cells.training_set.astype(str)

    def sim(genes, size):
        d = cells[cells.group.str.startswith("GNN") & cells.group.str.contains(genes) & n.str.replace(",", "").str.contains(size)]
        assert len(d), (genes, size)
        return d.gain_over_shuffled.tolist()

    pairs = cells[cells.group.str.contains("dge") & n.str.replace(",", "").str.contains("6000")]
    assert len(pairs) == 1, pairs
    return dict(main=([main.cv_difference], (main.cv_ci_low, main.cv_ci_high)), null=([null["diff"]], None),
                swap=((swap.c_string - swap.c_shuffled).tolist(), None), small=(sim("2,000", "HNSC"), None),
                large=(sim("2,000", "6000"), None), right=(sim("30", "6000"), None),
                pairs=(pairs.gain_over_shuffled.tolist(), None))


def swap_partners(edges, swaps=200):
    """Exchange the partners of two random links, many times: every gene keeps its number of links."""
    rng, e = random.Random(3), [tuple(p) for p in edges]
    for _ in range(swaps):
        i, j = rng.sample(range(len(e)), 2)
        (a, b), (c, d) = e[i], e[j]
        new = [frozenset((a, d)), frozenset((c, b))]
        if len({a, b, c, d}) == 4 and not any(set(p) in map(set, e) for p in new):
            e[i], e[j] = (a, d), (c, b)
    return e


def workflow(theme):
    a = Art(theme, 880, 1010, "The study workflow",
            "a, public data. b, every model trained with the real network, a shuffled network and no network. c, seven "
            "questions, each answered by the gain of the real over the shuffled network.")
    t = a.t
    a.panel(30, "a", "Collect public data", "scripts/, steps s01 to s02")
    for i, (name, what, use) in enumerate((
            ("TCGA-HNSC", f"{FLOW['patients']} patients: gene expression, clinical data, follow-up", "real test"),
            ("STRING, Reactome", "known links between genes", "the biology"),
            ("TCGA Pan-Cancer", f"gene expression of {FLOW['pancan']:,} patients", "simulations"))):
        y = 64 + i * 31
        a.text(44, y, name, 18, weight=700)
        a.text(220, y, what, 18)
        a.text(868, y, use, 17, t["soft"], anchor="end")
    a.line(12, 150, 868, 150, t["line"])

    a.panel(186, "b", "Train every graph model three times, changing only the network", "steps s03 to s05")
    pos = [(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(6)]
    pos = [(x * 34, y * 34) for x, y in pos] + [(x * 34 + 92, y * 34) for x, y in pos]
    real = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 4), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 6), (0, 9)]
    shuf = swap_partners(real)
    deg = lambda e: [sum(k in p for p in e) for k in range(12)]
    assert deg(real) == deg(shuf) and len({frozenset(p) for p in shuf}) == len(shuf)
    for x0, edges, color, name, what in ((92, real, t["bio"], "Biological", "real partners"),
                                         (382, shuf, t["shuf"], "Shuffled", "same number of links, random partners"),
                                         (672, [], t["none"], "No network", "genes only")):
        for i, j in edges:
            a.line(x0 + pos[i][0], 250 + pos[i][1], x0 + pos[j][0], 250 + pos[j][1], color, 1.8)
        for x, y in pos:
            a.dot(x0 + x, 250 + y, 6, color)
        a.text(x0 + 46, 316, name, 18, color, 700, "middle")
        a.text(x0 + 46, 338, what, 16, t["soft"], anchor="middle")
    a.text(44, 374, "Same patients, same genes, same settings. If the biology matters, the first must beat the second.", 18)
    a.line(12, 396, 868, 396, t["line"])

    a.panel(432, "c", "Question the answer, seven times", "steps s05 to s22")
    R = results()
    qs = (("main", "Real patients: does the biology help?", "GCN with STRING, 95% interval"),
          ("null", "Was that one unlucky run?", "50 runs on STRING, 50 random networks"),
          ("swap", "Do trained models use the network?", "network swapped, 4 GNN types"),
          ("small", "Can GNNs find a planted signal?", "simulated, 330 patients, all 2,000 genes"),
          ("large", "Do more patients help?", "simulated, 6,000 patients, all 2,000 genes"),
          ("right", "And with only the 30 right genes?", "simulated, 6,000 patients"),
          ("pairs", "And a model that reads gene pairs?", "simulated, 6,000 patients, all 2,000 genes"))
    X = lambda v: 480 + (v + .05) / .35 * 370
    top, gap = 486, 62
    bottom = top + gap * len(qs) - 14
    a.box(X(-.02), top - 26, X(.02) - X(-.02), bottom - top + 26, t["none"], .2)
    a.line(X(0), top - 26, X(0), bottom, t["soft"])
    for i, (key, q, how) in enumerate(qs):
        y = top + i * gap
        a.text(12, y + 2, str(i + 1), 21, t["bio"], 700)
        a.text(44, y, q, 19, weight=700)
        a.text(44, y + 22, how, 16, t["soft"])
        dots, ci = R[key]
        if ci:
            a.line(X(ci[0]), y + 4, X(ci[1]), y + 4, t["bio"], 2.5)
        for v in dots:
            a.dot(X(v), y + 4, 7, t["bio"])
        if len(dots) == 1:
            right = max(dots + [ci[1] if ci else -1])
            if X(right) > 780:
                a.text(X(right) - 14, y + 10, signed(dots[0]), 17, weight=700, anchor="end")
            else:
                a.text(X(right) + 14, y + 10, signed(dots[0]), 17, weight=700)
    a.line(X(-.05), bottom, X(.30), bottom, t["soft"])
    for v in (-.05, 0, .05, .1, .15, .2, .25, .3):
        a.line(X(v), bottom, X(v), bottom + 6, t["soft"])
        a.text(X(v), bottom + 24, "0" if v == 0 else f"{v:.2f}".replace("-", "−"), 15, t["soft"], anchor="middle")
    a.text(X(.125), bottom + 48, "Gain of the real over the shuffled network (C-index)", 17, t["soft"], anchor="middle")
    a.text(44, bottom + 24, "Grey band: gains below 0.02.", 16, t["soft"])
    a.text(44, bottom + 45, "One dot: one model or setting.", 16, t["soft"])
    a.save(f"workflow-{theme}.svg")
    return R


if __name__ == "__main__":
    for theme in THEMES:
        opening(theme)
        one_gene(theme)
        patient_flow(theme)
        R = workflow(theme)
    for k, (d, ci) in R.items():
        print(k, [round(v, 4) for v in d], ci)
