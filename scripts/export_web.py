#!/usr/bin/env python3
"""Collect the results that the website shows, from outputs/. No result is typed by hand and nothing is trained.

python scripts/export_web.py             writes web/data/study.json (needs only this repository)
python scripts/export_web.py --network   also writes web/data/network.json: the STRING links and one shuffled copy.
                                         Needs the genegraph environment and steps 1 and 2 of run_study.sh.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, WEB = ROOT / "outputs", ROOT / "web/data"
SIM = OUT / "positive_control"
# what is compared: model, real network, shuffled copy, no network
FAMILIES = {"gcn": ("gcn_string", "gcn_shuffled", "gcn_empty"),
            "gcn_reactome": ("gcn_reactome", "gcn_reactomeshuffled", "gcn_empty"),
            "gat": ("gat_string", "gat_shuffled", "gat_empty"),
            "sage": ("sage_string", "sage_shuffled", "sage_empty"),
            "gcnpool": ("gcnpool_string", "gcnpool_shuffled", "gcnpool_empty")}


def comparisons():
    folds = pd.read_csv(OUT / "cv/main/fold_cindex.csv").pivot(index="fold", columns="model", values="cindex")
    cv = pd.read_csv(OUT / "cv/main/contrasts.csv").drop_duplicates("contrast").set_index("contrast")
    test = pd.read_csv(OUT / "test/test_contrasts.csv").set_index("contrast")
    out = {}
    for name, models in FAMILIES.items():
        out[name] = {"rounds": [folds[m].round(6).tolist() for m in models], "gain": []}
        for other in models[1:]:
            key = f"{models[0]} - {other}"
            out[name]["gain"].append({"cv": [round(cv[c][key], 6) for c in ("diff", "ci_lo", "ci_hi")],
                                      "test": round(test["diff"][key], 6) if key in test.index else None})
    return out


def swaps():
    d = pd.concat([pd.read_csv(OUT / "graph_swap" / f) for f in ("graph_swap.csv", "graph_swap_rev11.csv")])
    return {m: g[["c_string", "c_shuffled", "c_none"]].round(6).T.values.tolist() for m, g in d.groupby("model")}


def gains(d, keys):
    """Real minus shuffled network, one value for each simulation."""
    d = d[d.model.str.contains("_")].copy()
    d[["arch", "graph"]] = d.model.str.rsplit("_", n=1).tolist()
    w = d[d.graph.isin(["string", "shuffled"])].pivot_table(index=[*keys, "arch"], columns="graph", values="cindex")
    return (w.string - w.shuffled).dropna()


def simulations():
    """The boundary map (outputs/boundary/cells.csv) with the single simulations behind each cell."""
    read = lambda f: pd.read_csv(SIM / f)
    full, few, light, tests = (read(f"scale/{f}") for f in ("runs.csv", "module_only/runs.csv", "light_full/runs.csv", "diagnostics/runs.csv"))
    hnsc = pd.concat([read("decorrelated/runs.csv"), read("decorrelated/edgeprod_runs.csv")]).query("beta == 2")
    tests = tests[tests.model.str.startswith("edgeprod_lasso")].replace({"model": {"edgeprod_lasso_": "eplasso_"}}, regex=True)
    ALL, FEW, EDGE = "GNN, 2,000 genes, {} reg.", "GNN, 30 module genes, {} reg.", "Edge-product Cox, 2,000 genes"
    runs = {}

    def add(d, group, column=None):
        d = d.assign(column=d.n_train.astype(str) if column is None else column)
        for (col, arch), g in gains(d, ["column", "sim"]).groupby(level=["column", "arch"]):
            runs[group, arch, col] = g.tolist()
    add(full, ALL.format("main")), add(light, ALL.format("light")), add(tests, EDGE)
    for cfg, g in few.groupby("cfg"):
        add(g, FEW.format(cfg))
    add(hnsc[~hnsc.model.str.startswith(("eplasso", "lapcox"))], ALL.format("main"), "HNSC")
    add(hnsc[hnsc.model.str.startswith("eplasso")], EDGE, "HNSC")
    cells = pd.read_csv(OUT / "boundary/cells.csv", dtype={"col": str})
    out = []
    for c in cells[~cells.group.str.startswith("Laplacian")].itertuples():
        r = runs.pop((c.group, c.arch, c.col))
        assert abs(sum(r) / len(r) - c.gain) < 1e-9 and len(r) == c.nsim, c
        out.append({"model": c.arch, "genes": 30 if "30 module" in c.group else 2000,
                    "training": None if c.group == EDGE else "light" if "light" in c.group else "main",
                    "patients": 330 if c.col == "HNSC" else int(c.col), "hnsc": c.col == "HNSC",
                    "gain": round(c.gain, 6), "runs": [round(x, 4) for x in r], "real": round(c.c_string, 4), "verdict": c.verdict})
    assert not runs, runs.keys()
    return out


def additive():
    d = pd.read_csv(SIM / "positive_control_runs.csv").query("signal == 'module' and beta == 1")
    w = d.pivot(index="sim", columns="graph", values="cindex")
    return {"runs": (w.string - w.shuffled).round(4).tolist(), "gain": round((w.string - w.shuffled).mean(), 6), "real": round(w.string.mean(), 4)}


def genes():
    links = pd.read_csv(OUT / "interpret/gene_degree.csv", index_col=0).degree
    share = pd.read_csv(OUT / "interpret_rev1/mean_attributions.csv", index_col=0)
    alone = pd.read_csv(OUT / "interpret/univariate_cox.csv", index_col=0).loc[share.index]
    s = pd.read_csv(OUT / "interpret_rev1/attribution_summary.csv", index_col=0)
    return {"variants": list(share), "names": list(share.index), "links": links.loc[share.index].tolist(),
            "importance": {v: [float(f"{x:.5g}") for x in share[v] * len(share)] for v in share},   # 1 = the average gene
            "hr": alone.hr.round(3).tolist(), "p": [float(f"{x:.3g}") for x in alone.p], "fdr": alone.fdr.round(3).tolist(),
            "summary": {v: [round(s.rho_degree[v], 4), round(s.rho_univariate[v], 4), int(s.top100_isolated[v])] for v in share}}


def export():
    return {"models": comparisons(), "swap": swaps(), "simulations": simulations(), "additive": additive(), "genes": genes()}


def network():
    sys.path.insert(0, str(ROOT / "code"))
    from hgg.graphs import edge_index, shuffle_degree_preserving, string_edges
    names = pd.read_csv(OUT / "interpret_rev1/genes.csv").iloc[:, 0].tolist()
    real = edge_index(string_edges(700), names)
    copy = shuffle_degree_preserving(real, len(names), seed=0)          # the copy shown in the README
    return {k: sorted([int(a), int(b)] for a, b in e.T if a < b) for k, e in (("real", real), ("shuffled", copy))}


if __name__ == "__main__":
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "study.json").write_text(json.dumps(export(), separators=(",", ":")) + "\n")
    if "--network" in sys.argv:
        (WEB / "network.json").write_text(json.dumps(network(), separators=(",", ":")) + "\n")
