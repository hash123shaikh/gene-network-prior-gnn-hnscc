"""Step 2: held-out test set (20%, stratified by PFI event) + 5-fold x 5-repeat CV on the development set."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from hgg.data import load_processed, PROC

SEED = 2026
_, clin = load_processed()
y = clin.pfi.astype(int)
dev, test = train_test_split(clin.index, test_size=0.2, stratify=y, random_state=SEED)
rows = [{'patient': p, 'set': 'test', 'repeat': -1, 'fold': -1} for p in test]
for r in range(5):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED + r)
    for f, (_, va) in enumerate(skf.split(dev, y.loc[dev])):
        rows += [{'patient': dev[i], 'set': 'dev', 'repeat': r, 'fold': f} for i in va]
S = pd.DataFrame(rows)
S.to_csv(PROC / 'splits.csv', index=False)
# checks
d = S[S.set == 'dev']
assert set(d.patient).isdisjoint(set(test))
assert (d.groupby(['repeat', 'patient']).size() == 1).all(), 'patient in two folds of one repeat'
assert d.groupby('repeat').patient.nunique().eq(len(dev)).all()
print(f'dev={len(dev)} (events {int(y.loc[dev].sum())}), test={len(test)} (events {int(y.loc[test].sum())}); 25 CV folds; checks passed')
