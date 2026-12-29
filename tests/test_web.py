"""The website shows the numbers of the study: compares web/data/ with outputs/ and tables/. Run: pytest tests"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_web import export  # noqa: E402

STUDY = json.loads((ROOT / "web/data/study.json").read_text())
LINKS = json.loads((ROOT / "web/data/network.json").read_text())
NAMES = {"gcn": "GCN", "gat": "GAT", "sage": "SAGE", "gcnpool": "GCN pooled"}


def test_data_file_is_up_to_date():
    assert STUDY == json.loads(json.dumps(export()))


def test_comparisons_equal_the_published_table():
    table = pd.read_csv(ROOT / "tables/T1_network_comparisons.csv").set_index("comparison")
    rows = [(k, f"{n}, STRING vs {n}, {other}", i) for k, n in NAMES.items() for i, other in enumerate(("shuffled", "no network"))]
    rows += [("gcn_reactome", "GCN, Reactome vs GCN, shuffled Reactome", 0), ("gcn_reactome", "GCN, Reactome vs GCN, no network", 1)]
    for model, name, i in rows:
        shown, row = STUDY["models"][model], table.loc[name]
        assert np.allclose(shown["gain"][i]["cv"], row[["cv_difference", "cv_ci_low", "cv_ci_high"]].astype(float), atol=6e-5), name
        test = shown["gain"][i]["test"]
        assert pd.isna(row.test_difference) if test is None else abs(test - row.test_difference) < 6e-5, name
        assert abs(np.mean(shown["rounds"][0]) - np.mean(shown["rounds"][i + 1]) - row.cv_difference) < 6e-5, name


def test_simulations_equal_the_published_map():
    table = pd.read_csv(ROOT / "tables/T5_boundary_map_cells.csv")
    table = table[~table.group.str.startswith("Laplacian")]
    assert sorted((s["model"], round(s["gain"], 4), s["verdict"], len(s["runs"])) for s in STUDY["simulations"]) == \
        sorted(zip(table.arch, table.gain_over_shuffled, table.verdict, table.n_simulations))


def test_networks_are_the_ones_of_the_study():
    genes = STUDY["genes"]
    degree = {k: np.bincount(np.array(e).ravel(), minlength=2000).tolist() for k, e in LINKS.items()}
    assert degree["real"] == degree["shuffled"] == genes["links"]          # every gene keeps its number of links
    readme = json.loads((ROOT / "docs/images/figure_data.json").read_text())
    me = genes["names"].index(readme["gene"])
    for k, e in LINKS.items():
        assert len({tuple(p) for p in e}) == len(e) == 5112
        assert sorted(genes["names"][b if a == me else a] for a, b in e if me in (a, b)) == readme["links"]["string" if k == "real" else k]


def test_importance_follows_links_as_reported():
    genes, links = STUDY["genes"], pd.Series(STUDY["genes"]["links"])
    for v, (rho, _, isolated) in genes["summary"].items():
        share = pd.Series(genes["importance"][v])
        assert abs(share.rank().corr(links.rank()) - rho) < 1e-3, v
        assert (links[share.nlargest(100).index] == 0).sum() == isolated, v
        assert abs(share.mean() - 1) < 1e-3, v
