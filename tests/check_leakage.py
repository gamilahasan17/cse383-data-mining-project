"""Leakage-firewall checks (run: python tests/check_leakage.py). Plain asserts, no pytest needed."""
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rule_list import OrderedRuleList  # noqa: E402
import run_all  # noqa: E402

ds = load_breast_cancer()
X, y = ds.data, (ds.target == 0).astype(int)
idx = np.arange(len(y))
dev, test = train_test_split(idx, test_size=run_all.TEST_SIZE, stratify=y, random_state=run_all.SEED)

# 1. locked test rows are disjoint from development rows and match the saved list
assert set(dev).isdisjoint(test)
saved = ROOT / "results" / "test_indices.txt"
if saved.exists():
    assert np.array_equal(np.sort(test), np.loadtxt(saved, dtype=int)), "test split changed"
print("OK 1: development and locked test are disjoint; test indices match results/test_indices.txt")

# 2. every outer CV fold uses development rows only (indices are positions inside dev)
outer = RepeatedStratifiedKFold(n_splits=run_all.OUTER_SPLITS, n_repeats=run_all.OUTER_REPEATS,
                                random_state=run_all.SEED)
for tr, va in outer.split(X[dev], y[dev]):
    assert set(dev[tr]).isdisjoint(test) and set(dev[va]).isdisjoint(test)
    assert set(tr).isdisjoint(va)
print("OK 2: all 50 outer folds are inside development; train/validation disjoint")

# 3. the rule list's only learned preprocessing (cut points) comes from the rows it is fitted on
tr = dev[: len(dev) // 2]
m = OrderedRuleList().fit(X[tr], y[tr])
qs = np.linspace(0, 1, m.n_cuts + 2)[1:-1]
for j in range(X.shape[1]):
    assert np.allclose(m.cuts_[j], np.unique(np.quantile(X[tr, j], qs)))
m_all = OrderedRuleList().fit(X, y)
assert any(not np.array_equal(a, b) for a, b in zip(m.cuts_, m_all.cuts_)), \
    "cut points identical with/without extra rows - check would be uninformative"
print("OK 3: rule-list cut points are learned from the training rows only")
print("ALL LEAKAGE CHECKS PASSED")
