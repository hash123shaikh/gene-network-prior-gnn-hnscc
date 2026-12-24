"""Survival metrics: Harrell C, Uno C, time-dependent AUC, integrated Brier score; Breslow baseline."""
import numpy as np
from scipy import stats


def harrell_c(time, event, risk):
    time, event, risk = map(np.asarray, (time, event, risk))
    order = np.argsort(time)
    t, e, r = time[order], event[order], risk[order]
    conc = ties = n = 0.0
    for i in np.where(e == 1)[0]:
        later = t > t[i]
        if not later.any():
            continue
        rr = r[later]
        n += rr.size
        conc += (r[i] > rr).sum()
        ties += (r[i] == rr).sum()
    return (conc + 0.5 * ties) / n if n else np.nan


def _struct(time, event):
    from sksurv.util import Surv
    return Surv.from_arrays(event=np.asarray(event).astype(bool), time=np.asarray(time, float))


def uno_c(tr_time, tr_event, time, event, risk, tau):
    from sksurv.metrics import concordance_index_ipcw
    return concordance_index_ipcw(_struct(tr_time, tr_event), _struct(time, event), np.asarray(risk), tau=tau)[0]


def td_auc(tr_time, tr_event, time, event, risk, t):
    from sksurv.metrics import cumulative_dynamic_auc
    return cumulative_dynamic_auc(_struct(tr_time, tr_event), _struct(time, event), np.asarray(risk), [t])[0][0]


def breslow(tr_time, tr_event, tr_risk):
    """Baseline cumulative hazard H0 at unique event times (risk = linear predictor)."""
    t, e, r = map(np.asarray, (tr_time, tr_event, tr_risk))
    er = np.exp(r - r.max())
    ut = np.unique(t[e == 1])
    H = np.cumsum([e[t == u].sum() / er[t >= u].sum() for u in ut])
    return ut, H, r.max()


def surv_prob(base, risk, times):
    ut, H, shift = base
    Ht = np.array([H[ut <= s][-1] if (ut <= s).any() else 0.0 for s in times])
    return np.exp(-np.outer(np.exp(np.asarray(risk) - shift), Ht))


def ibs(tr_time, tr_event, time, event, surv, times):
    from sksurv.metrics import integrated_brier_score
    return integrated_brier_score(_struct(tr_time, tr_event), _struct(time, event), surv, times)


def corrected_t(diffs, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test for repeated CV differences. Returns mean, 95% CI, p."""
    d = np.asarray(diffs, float)
    k = d.size
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    se = np.sqrt(var)
    tval = d.mean() / se
    p = 2 * stats.t.sf(abs(tval), k - 1)
    h = stats.t.ppf(0.975, k - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, p
