"""Step 1: processed expression + clinical tables; checks the cohort counts (519 patients, 197 PFI events)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgg.data import load_expression, load_clinical, PROC
from hgg.graphs import string_edges

PROC.mkdir(parents=True, exist_ok=True)
ex = load_expression()
clin = load_clinical()
keep = clin.index[clin.pfi.notna() & clin.pfi_time.notna() & (clin.pfi_time > 0)].intersection(ex.index)
ex, clin = ex.loc[keep], clin.loc[keep]
# genes: expressed (mean log2 >= 1 overall is label-free) and present in STRING >= 400
e400 = string_edges(400)
for s in (700, 900):
    string_edges(s)
in_string = set(e400.a) | set(e400.b)
genes = [g for g in ex.columns if g in in_string and ex[g].mean() >= 1.0 and ex[g].std() > 0]
ex = ex[genes]
ex.to_pickle(PROC / 'expression.pkl')
clin.to_pickle(PROC / 'clinical.pkl')
n, ev = len(clin), int(clin.pfi.sum())
print(f'patients={n} pfi_events={ev} genes={ex.shape[1]}')
print(clin[['stage', 'site', 'hpv', 'radiotherapy', 'smoking']].apply(lambda c: c.value_counts().to_dict()).to_string())
assert n == 519 and ev == 197, 'cohort counts differ from the feasibility check'
