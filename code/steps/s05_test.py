"""Step 5: train every model on the full development set (5 seeds for stochastic models, risks averaged)
and evaluate once on the held-out test set. Metrics with 1000-sample bootstrap CIs; paired bootstrap
for the pre-specified contrasts. Resumable: per-model test risks are cached.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from joblib import Parallel, delayed
from hgg.data import load_processed, PROC, ROOT
from hgg.experiment import ALL as _ALL, run_fit
ALL = _ALL + ['gcn_reactomeshuffled', 'clin_cox_path', 'ridge', 'lapcox_string', 'lapcox_shuffled', 'gcnpool_string', 'gcnpool_shuffled', 'gcnpool_empty', 'eplasso_string', 'eplasso_shuffled']
from hgg import metrics as M

OUT = ROOT / 'outputs' / 'test'
OUT.mkdir(parents=True, exist_ok=True)
expr, clin = load_processed()
S = pd.read_csv(PROC / 'splits.csv')
dev = S[S.set == 'dev'].drop_duplicates('patient').patient.tolist()
test = S[S.set == 'test'].patient.tolist()
DET = {'clin_cox', 'lasso_genes', 'lasso_clin_genes', 'clin_cox_path', 'ridge', 'lapcox_string', 'lapcox_shuffled'}
SEEDS = [11, 22, 33, 44, 55]


def fit(m, s):
    fn = OUT / 'fits' / f'{m}_s{s}.npz'
    if fn.exists():
        return
    import torch
    torch.set_num_threads(2)
    r = run_fit(m, expr, clin, dev, test, seed=s)
    fn.parent.mkdir(exist_ok=True)
    np.savez(fn, risk_tr=r['risk_tr'], risk_te=r['risk_te'], genes=r['genes'])


jobs = [(m, s) for m in ALL for s in (SEEDS[:1] if m in DET else SEEDS)]
Parallel(n_jobs=8)(delayed(fit)(*j) for j in jobs)

t_tr, e_tr = clin.loc[dev, 'pfi_time'].to_numpy(float), clin.loc[dev, 'pfi'].to_numpy(int)
t_te, e_te = clin.loc[test, 'pfi_time'].to_numpy(float), clin.loc[test, 'pfi'].to_numpy(int)
TAU, T2 = 3 * 365.25, 2 * 365.25
grid = np.linspace(90, TAU, 30)


def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


risks, base = {}, {}
for m in ALL:
    ss = SEEDS[:1] if m in DET else SEEDS
    F = [np.load(OUT / 'fits' / f'{m}_s{s}.npz') for s in ss]
    # average standardised risks over seeds (scale-free ensembling)
    mu = [f['risk_tr'].mean() for f in F]
    sd = [f['risk_tr'].std() + 1e-12 for f in F]
    risks[m] = np.mean([(f['risk_te'] - a) / b for f, a, b in zip(F, mu, sd)], 0)
    rtr = np.mean([(f['risk_tr'] - a) / b for f, a, b in zip(F, mu, sd)], 0)
    # calibrate the scale of the ensembled score by a 1-covariate Cox fit on the training risks
    cph = CoxPHFitter().fit(pd.DataFrame({'t': t_tr, 'e': e_tr, 'r': rtr}), 't', 'e')
    beta = cph.params_['r']
    base[m] = (M.breslow(t_tr, e_tr, beta * rtr), beta)
pd.DataFrame(risks, index=test).to_csv(OUT / 'test_risks.csv')
# calibration slope on the test set: Cox coefficient of the calibrated linear predictor (1 = ideal, <1 = overfit)
cal = []
for m in ALL:
    lp = base[m][1] * risks[m]
    c = CoxPHFitter().fit(pd.DataFrame({'t': t_te, 'e': e_te, 'lp': lp}), 't', 'e')
    ci = c.confidence_intervals_.loc['lp']
    cal.append({'model': m, 'slope': c.params_['lp'], 'lo': ci.iloc[0], 'hi': ci.iloc[1], 'train_beta': base[m][1]})
pd.DataFrame(cal).to_csv(OUT / 'calibration_slope.csv', index=False)
print(pd.DataFrame(cal).round(3).to_string(index=False))


# IPCW metrics need test follow-up inside the training follow-up range: administrative censoring at 5 y
ADMIN = 5 * 365.25
tc_te = np.minimum(t_te, ADMIN)
ec_te = np.where(t_te > ADMIN, 0, e_te)


def _safe(f):
    try:
        return f()
    except Exception:
        return np.nan


def metric_set(m, idx):
    r = risks[m][idx]
    b, beta = base[m]
    t, e = tc_te[idx], ec_te[idx]
    g = grid[(grid < t.max()) & (grid > t.min())]
    return {'harrell': M.harrell_c(t_te[idx], e_te[idx], r),
            'uno': _safe(lambda: M.uno_c(t_tr, e_tr, t, e, r, TAU)),
            'auc2y': _safe(lambda: M.td_auc(t_tr, e_tr, t, e, r, T2)),
            'ibs': _safe(lambda: M.ibs(t_tr, e_tr, t, e, M.surv_prob(b, beta * r, g), g))}


rng = np.random.default_rng(2026)
n = len(test)
boots = [rng.integers(0, n, n) for _ in range(1000)]
rows = []
B = {}
for m in ALL:
    point = metric_set(m, np.arange(n))
    bs = pd.DataFrame([metric_set(m, i) for i in boots])
    B[m] = bs
    for k, v in point.items():
        rows.append({'model': m, 'metric': k, 'value': v, 'lo': bs[k].quantile(0.025), 'hi': bs[k].quantile(0.975)})
T = pd.DataFrame(rows)
T.to_csv(OUT / 'test_metrics.csv', index=False)
print(T[T.metric.isin(['harrell', 'uno', 'auc2y', 'ibs'])].pivot(index='model', columns='metric', values='value').round(3))

CONTR = [('gcn_string', 'gcn_shuffled'), ('gcn_string', 'gcn_empty'), ('gcn_reactome', 'gcn_shuffled'),
         ('gcn_reactome', 'gcn_reactomeshuffled'), ('gcn_reactome', 'gcn_empty'),
         ('gat_string', 'gat_shuffled'), ('gat_string', 'gat_empty'), ('gcn_string', 'lasso_genes'),
         ('lasso_clin_genes', 'clin_cox'),
         ('lapcox_string', 'lapcox_shuffled'), ('gcnpool_string', 'gcnpool_shuffled'), ('gcnpool_string', 'gcnpool_empty'),
         ('clin_cox_path', 'clin_cox'), ('gcn_string', 'clin_cox_path'),
         ('eplasso_string', 'eplasso_shuffled'), ('eplasso_string', 'lasso_genes')]
cr = []
for x, y in CONTR:
    d = B[x]['harrell'] - B[y]['harrell']
    p0 = M.harrell_c(t_te, e_te, risks[x]) - M.harrell_c(t_te, e_te, risks[y])
    cr.append({'contrast': f'{x} - {y}', 'diff': p0, 'lo': d.quantile(0.025), 'hi': d.quantile(0.975),
               'p_boot': min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
C = pd.DataFrame(cr)
C.to_csv(OUT / 'test_contrasts.csv', index=False)
print(C.round(4).to_string(index=False))
