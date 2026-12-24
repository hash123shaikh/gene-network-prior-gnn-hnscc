"""Penalised linear Cox models fitted with full-batch L-BFGS: ridge, and network-Laplacian (graph-regularised) Cox
   loss = Breslow partial likelihood / n_events + a * ||b||^2 + c * b' L b,  L = I - D^-1/2 A D^-1/2 (normalised).
Penalties are chosen by inner three-fold cross-validation (Harrell C) on the training patients only."""
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from .models import cox_loss
from .metrics import harrell_c

A_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


def laplacian(ei, n):
    if ei.size == 0:
        return None
    A = torch.zeros(n, n)
    A[ei[0], ei[1]] = 1.0
    d = A.sum(1)
    dinv = torch.where(d > 0, d.pow(-0.5), torch.zeros_like(d))
    L = torch.diag((d > 0).float()) - dinv[:, None] * A * dinv[None, :]
    return L


def fit_cox(X, t, e, a, c, L):
    X, t, e = torch.tensor(X), torch.tensor(t, dtype=torch.float32), torch.tensor(e, dtype=torch.float32)
    b = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=1, max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = cox_loss(X @ b, t, e) + a * (b * b).sum()
        if L is not None and c > 0:
            loss = loss + c * (b @ (L @ b))
        loss.backward()
        return loss
    opt.step(closure)
    return b.detach().numpy()


def fit_select(X, t, e, L, use_graph, seed):
    grid = [(a, c) for a in A_GRID for c in (C_GRID if use_graph else [0.0])]
    score = np.zeros(len(grid))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, e):
        for k, (a, c) in enumerate(grid):
            b = fit_cox(X[tr], t[tr], e[tr], a, c, L)
            score[k] += harrell_c(t[va], e[va], X[va] @ b)
    a, c = grid[int(np.argmax(score))]
    return fit_cox(X, t, e, a, c, L), a, c
