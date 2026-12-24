"""One fit = (model variant, training patients, evaluation patients, settings) -> risk scores."""
import numpy as np
import pandas as pd
from .data import clinical_design, pathologic_design
from .graphs import (string_edges, string_exp_edges, reactome_edges, edge_index, shuffle_degree_preserving,
                     empty_graph, graph_stats)
from .train import select_genes, standardise, fit_nn, predict, gnn_factory, mlp_factory, NN_CFG

BASELINES = ['clin_cox', 'lasso_genes', 'lasso_clin_genes', 'rsf', 'mlp']
GRAPH_MODELS = ['gcn_string', 'gcn_shuffled', 'gcn_empty', 'gcn_reactome', 'gat_string', 'gat_shuffled', 'gat_empty']
# added in revision 1 (reviewer requests): matched Reactome shuffle, normalisation ablation, evidence-restricted STRING
REV6_MODELS = ['eplasso_string', 'eplasso_shuffled']
REV3_MODELS = ['clin_cox_path', 'ridge', 'lapcox_string', 'lapcox_shuffled', 'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty']
REV1_MODELS = ['gcn_reactomeshuffled', 'sage_string', 'sage_shuffled', 'sage_empty', 'gcn_stringexp', 'gcn_stringexpshuffled']
ALL = BASELINES + GRAPH_MODELS


def _surv(t, e):
    from sksurv.util import Surv
    return Surv.from_arrays(event=e.astype(bool), time=t.astype(float))


def _fit_path(X, y, alphas, penalty_factor):
    """Fit a Coxnet path; if the smallest penalties diverge numerically, drop them and retry."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    alphas = np.sort(np.asarray(alphas))[::-1]
    for _ in range(60):
        try:
            m = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=alphas, max_iter=200000, penalty_factor=penalty_factor)
            return m.fit(X, y)
        except ArithmeticError:
            if len(alphas) > 1:
                alphas = alphas[:-max(1, len(alphas) // 8)]
            else:
                alphas = alphas * 2.0
    raise ArithmeticError('coxnet path did not converge')


def _coxnet(Xtr, ytr, penalty_factor=None, seed=0):
    """Lasso Cox; penalty chosen by inner 3-fold CV (Harrell C) on the training patients only."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sklearn.model_selection import StratifiedKFold
    from .metrics import harrell_c
    a_max = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=2, alpha_min_ratio=0.5, max_iter=200000,
                                   penalty_factor=penalty_factor)
    try:
        a_max.fit(Xtr, ytr)
        top = a_max.alphas_[0]
    except ArithmeticError:
        top = 1.0
    alphas = np.geomspace(top, top * 0.02, 40)
    alphas = _fit_path(Xtr, ytr, alphas, penalty_factor).alphas_
    ev = ytr['event']
    scores = np.zeros(len(alphas))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr, ev):
        m = _fit_path(Xtr[tr], ytr[tr], alphas, penalty_factor)
        for k, a in enumerate(alphas):
            if a < m.alphas_.min() - 1e-12:
                scores[k] = -np.inf
                continue
            r = m.predict(Xtr[va], alpha=a)
            scores[k] += harrell_c(ytr['time'][va], ytr['event'][va], r) if np.std(r) > 0 else 0.5
    order = np.argsort(-scores)
    for k in order:
        try:
            final = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[alphas[k]], max_iter=200000,
                                           penalty_factor=penalty_factor).fit(Xtr, ytr)
            return final, alphas[k]
        except ArithmeticError:
            continue
    raise ArithmeticError('no stable lasso penalty')


def select_connected(X_tr, edges, n_genes):
    """Most variable genes such that every selected gene has >=1 link to another selected gene (iterative)."""
    order = list(X_tr.var().sort_values(ascending=False).index)
    dropped = set()
    for _ in range(100):
        genes = [g for g in order if g not in dropped][:n_genes]
        deg0 = np.bincount(edge_index(edges, genes)[0], minlength=len(genes))
        iso = {g for g, d in zip(genes, deg0) if d == 0}
        if not iso:
            break
        dropped |= iso
    return pd.Index(genes)


def run_fit(variant, expr, clin, tr_ids, te_ids, seed=0, n_genes=2000, string_score=700, device='cpu',
            cfg=NN_CFG, return_model=False, connected_only=False, shuffle_seed=None, time_col='pfi_time',
            event_col='pfi', edges_override=None):
    t_tr, e_tr = clin.loc[tr_ids, time_col].to_numpy(float), clin.loc[tr_ids, event_col].to_numpy(int)
    if connected_only:
        # iterative selection: take the n most variable genes, drop those without a link to another selected gene,
        # refill from the next most variable, until every modelled gene has at least one STRING link (label-free)
        genes = select_connected(expr.loc[tr_ids], string_edges(string_score), n_genes)
    else:
        genes = select_genes(expr.loc[tr_ids], n_genes)
    Xtr, Xte = standardise(expr.loc[tr_ids, genes], expr.loc[te_ids, genes])
    Xtr, Xte = Xtr.to_numpy(np.float32), Xte.to_numpy(np.float32)
    info = {'n_genes': len(genes)}
    model = None
    if variant in ('eplasso_string', 'eplasso_shuffled'):
        # Cox-LASSO on products of z-scores of STRING-linked gene pairs (true or degree-preserving shuffled edges)
        ei = edge_index(string_edges(string_score), list(genes))
        if variant.endswith('shuffled'):
            ei = shuffle_degree_preserving(ei, len(genes), seed=seed + 7919 if shuffle_seed is None else shuffle_seed)
        U = ei[:, ei[0] < ei[1]]
        Ftr, Fte = Xtr[:, U[0]] * Xtr[:, U[1]], Xte[:, U[0]] * Xte[:, U[1]]
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
        model, alpha = _coxnet(Ftr, _surv(t_tr, e_tr), None, seed)
        info.update(alpha=float(alpha), n_nonzero=int((model.coef_[:, 0] != 0).sum()), n_edges=int(U.shape[1]))
        r_tr, r_te = model.predict(Ftr), model.predict(Fte)
    elif variant in ('ridge', 'lapcox_string', 'lapcox_shuffled'):
        from .linear import fit_select, laplacian
        ei = empty_graph()
        if variant != 'ridge':
            ei = edge_index(string_edges(string_score), list(genes))
            if variant.endswith('shuffled'):
                ei = shuffle_degree_preserving(ei, len(genes), seed=seed + 7919 if shuffle_seed is None else shuffle_seed)
        L = laplacian(ei, len(genes))
        b, aa, cc = fit_select(Xtr, t_tr, e_tr, L, variant != 'ridge', seed)
        info.update(alpha=aa, lap=cc)
        r_tr, r_te = Xtr @ b, Xte @ b
        model = b
    elif variant in ('clin_cox', 'clin_cox_path'):
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        C = clinical_design(clin) if variant == 'clin_cox' else pathologic_design(clin)
        Ctr, Cte = C.loc[tr_ids], C.loc[te_ids]
        keep = Ctr.columns[Ctr.std() > 0]
        mu, sd = Ctr[keep].mean(), Ctr[keep].std()
        model = CoxPHSurvivalAnalysis(alpha=0.1).fit(((Ctr[keep] - mu) / sd).to_numpy(), _surv(t_tr, e_tr))
        r_tr = model.predict(((Ctr[keep] - mu) / sd).to_numpy())
        r_te = model.predict(((Cte[keep] - mu) / sd).to_numpy())
    elif variant in ('lasso_genes', 'lasso_clin_genes'):
        A_tr, A_te, pf = Xtr, Xte, None
        if variant == 'lasso_clin_genes':
            C = clinical_design(clin)
            Ctr, Cte = C.loc[tr_ids], C.loc[te_ids]
            keep = Ctr.columns[Ctr.std() > 0]
            mu, sd = Ctr[keep].mean(), Ctr[keep].std()
            A_tr = np.hstack([((Ctr[keep] - mu) / sd).to_numpy(), Xtr])
            A_te = np.hstack([((Cte[keep] - mu) / sd).to_numpy(), Xte])
            pf = np.r_[np.full(len(keep), 0.1), np.ones(Xtr.shape[1])]  # light penalty: unpenalised dummies diverge
        model, alpha = _coxnet(A_tr, _surv(t_tr, e_tr), pf, seed)
        info['alpha'] = float(alpha)
        info['n_nonzero'] = int((model.coef_[:, 0] != 0).sum())
        r_tr, r_te = model.predict(A_tr), model.predict(A_te)
    elif variant == 'rsf':
        from sksurv.ensemble import RandomSurvivalForest
        model = RandomSurvivalForest(n_estimators=500, min_samples_leaf=15, max_features='sqrt',
                                     n_jobs=4, random_state=seed).fit(Xtr, _surv(t_tr, e_tr))
        r_tr, r_te = model.predict(Xtr), model.predict(Xte)
    elif variant == 'mlp':
        model = fit_nn(mlp_factory(Xtr.shape[1], cfg), Xtr, t_tr, e_tr, seed, cfg, device)
        info.update(model.stop_info)
        r_tr, r_te = predict(model, Xtr, device), predict(model, Xte, device)
    else:
        kind, g = variant.split('_')
        n = len(genes)
        ss = seed + 7919 if shuffle_seed is None else shuffle_seed
        if edges_override is not None:  # e.g. an oracle graph containing only the planted module's edges
            ei = edge_index(edges_override, list(genes))
        elif g in ('string', 'shuffled'):
            ei = edge_index(string_edges(string_score), list(genes))
        elif g in ('stringexp', 'stringexpshuffled'):
            ei = edge_index(string_exp_edges(400), list(genes))
        elif g in ('reactome', 'reactomeshuffled'):
            ei = edge_index(reactome_edges(list(genes)), list(genes))
        else:
            ei = empty_graph()
        if g.endswith('shuffled'):
            ei = shuffle_degree_preserving(ei, n, seed=ss)
        info.update(graph_stats(ei, n))
        model = fit_nn(gnn_factory(n, ei, kind, cfg, device), Xtr, t_tr, e_tr, seed, cfg, device)
        info.update(model.stop_info)
        r_tr, r_te = predict(model, Xtr, device), predict(model, Xte, device)
    out = dict(risk_tr=np.asarray(r_tr, float), risk_te=np.asarray(r_te, float), genes=np.array(genes), **info)
    if return_model:
        out['model'] = model
        out['Xte'] = Xte
        out['Xtr'] = Xtr
    return out
