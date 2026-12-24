"""Gene-gene graphs: STRING, Reactome co-membership, degree-preserving shuffle, empty."""
import gzip
import zipfile
import numpy as np
import pandas as pd
import networkx as nx
from .data import RAW, PROC


def string_edges(score=700):
    """Undirected STRING edges between gene symbols at combined_score >= score (cached)."""
    f = PROC / f'string_edges_{score}.pkl'
    if f.exists():
        return pd.read_pickle(f)
    info = pd.read_csv(RAW / 'networks' / '9606.protein.info.v12.0.txt.gz', sep='\t', usecols=[0, 1])
    m = dict(zip(info.iloc[:, 0], info.iloc[:, 1]))
    L = pd.read_csv(RAW / 'networks' / '9606.protein.links.v12.0.txt.gz', sep=' ')
    L = L[L.combined_score >= score]
    a, b = L.protein1.map(m), L.protein2.map(m)
    e = pd.DataFrame({'a': np.minimum(a, b), 'b': np.maximum(a, b)}).dropna()
    e = e[e.a != e.b].drop_duplicates().reset_index(drop=True)
    PROC.mkdir(parents=True, exist_ok=True)
    e.to_pickle(f)
    return e


def string_exp_edges(score=400):
    """STRING edges supported by experimental or curated-database evidence alone (max channel >= score)."""
    f = PROC / f'string_exp_edges_{score}.pkl'
    if f.exists():
        return pd.read_pickle(f)
    info = pd.read_csv(RAW / 'networks' / '9606.protein.info.v12.0.txt.gz', sep='\t', usecols=[0, 1])
    m = dict(zip(info.iloc[:, 0], info.iloc[:, 1]))
    L = pd.read_csv(RAW / 'networks' / '9606.protein.links.detailed.v12.0.txt.gz', sep=' ',
                    usecols=['protein1', 'protein2', 'experimental', 'database'])
    L = L[np.maximum(L.experimental, L.database) >= score]
    a, b = L.protein1.map(m), L.protein2.map(m)
    e = pd.DataFrame({'a': np.minimum(a, b), 'b': np.maximum(a, b)}).dropna()
    e = e[e.a != e.b].drop_duplicates().reset_index(drop=True)
    e.to_pickle(f)
    return e


def graph_stats(ei, n):
    deg = np.bincount(ei[0], minlength=n) if ei.size else np.zeros(n, int)
    return {'n_edges': int(ei.shape[1] // 2), 'isolated': int((deg == 0).sum()), 'mean_degree': float(deg.mean()),
            'max_degree': int(deg.max()) if n else 0}


def reactome_sets(min_size=10, max_size=300):
    z = zipfile.ZipFile(RAW / 'networks' / 'ReactomePathways.gmt.zip')
    out = {}
    for line in z.read(z.namelist()[0]).decode().splitlines():
        p = line.split('\t')
        genes = set(p[2:])
        if min_size <= len(genes) <= max_size:
            out[p[0]] = genes
    return out


def reactome_edges(genes, max_size=100):
    """Genes linked if they share a Reactome pathway of <= max_size genes (keeps the graph sparse)."""
    gs = set(genes)
    E = set()
    for s in reactome_sets(min_size=5, max_size=max_size).values():
        g = sorted(s & gs)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                E.add((g[i], g[j]))
    return pd.DataFrame(sorted(E), columns=['a', 'b'])


def edge_index(edges, genes):
    """Edges restricted to `genes` -> (2, 2E) int array, both directions."""
    idx = {g: i for i, g in enumerate(genes)}
    e = edges[edges.a.isin(idx) & edges.b.isin(idx)]
    s = e.a.map(idx).to_numpy()
    t = e.b.map(idx).to_numpy()
    return np.vstack([np.r_[s, t], np.r_[t, s]]).astype(np.int64)


def shuffle_degree_preserving(ei, n_nodes, seed, swaps_per_edge=10):
    """Maslov-Sneppen double-edge swap on the undirected graph; keeps every node's degree."""
    und = ei[:, ei[0] < ei[1]]
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(und.T.tolist())
    m = G.number_of_edges()
    nx.double_edge_swap(G, nswap=swaps_per_edge * m, max_tries=swaps_per_edge * m * 20, seed=seed)
    u = np.array(G.edges()).T
    return np.vstack([np.r_[u[0], u[1]], np.r_[u[1], u[0]]]).astype(np.int64)


def empty_graph():
    return np.zeros((2, 0), dtype=np.int64)
