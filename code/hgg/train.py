"""Fold-level preprocessing and model fitting. Everything learned from data uses training patients only."""
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from .models import GeneGNN, MLPCox, cox_loss
from .metrics import harrell_c

# a priori hyperparameters, identical for every graph variant (fixed before any test-set evaluation)
NN_CFG = dict(hidden=8, layers=2, dropout=0.3, lr=3e-3, weight_decay=1e-3, max_epochs=400, patience=40)


def select_genes(X_tr, n):
    """Top-n variance genes in the training patients (label-free)."""
    v = X_tr.var(axis=0)
    return v.sort_values(ascending=False).index[:n]


def standardise(X_tr, X_te):
    mu, sd = X_tr.mean(0), X_tr.std(0).replace(0, 1)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def device_for(min_free_gb=6.0):
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free / 1e9 >= min_free_gb:
            return 'cuda'
    return 'cpu'


def fit_nn(make_model, X, t, e, seed, cfg=NN_CFG, device='cpu'):
    """Full-batch Adam on the Cox loss; early stopping on an inner 15% validation split (C-index)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    idx = np.arange(len(t))
    tr, va = train_test_split(idx, test_size=0.15, stratify=e, random_state=seed)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    tt = torch.tensor(t, dtype=torch.float32, device=device)
    et = torch.tensor(e, dtype=torch.float32, device=device)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    best, best_state, wait = -1, None, 0
    for ep in range(cfg['max_epochs']):
        model.train()
        opt.zero_grad()
        loss = cox_loss(model(Xt[tr]), tt[tr], et[tr])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            c = harrell_c(t[va], e[va], model(Xt[va]).cpu().numpy())
        if cfg.get('fixed_epochs'):
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best, wait = c, 0
            continue
        if c > best + 1e-4:
            best, wait = c, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg['patience']:
                break
    model.load_state_dict(best_state)
    model.eval()
    model.stop_info = {'best_epoch': ep - wait, 'epochs_run': ep + 1, 'best_val_c': best}
    return model


def predict(model, X, device='cpu', batch=128):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.tensor(X[i:i + batch], dtype=torch.float32, device=device)).cpu().numpy())
    return np.concatenate(out)


def gnn_factory(n_genes, edge_index, kind, cfg=NN_CFG, device='cpu'):
    ei = torch.as_tensor(edge_index)
    return lambda: GeneGNN(n_genes, ei, kind=kind, hidden=cfg['hidden'], layers=cfg['layers'],
                           dropout=cfg['dropout'], device=device)


def mlp_factory(n_in, cfg=NN_CFG):
    return lambda: MLPCox(n_in, hidden=64, dropout=cfg['dropout'])
