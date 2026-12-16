"""Leakage-firewall checks. Run after src/run_all.py:

    python tests/check_leakage.py            # prints the log and writes verification/leakage_check.txt

Plain asserts, no pytest needed. Each check tests saved artefacts or fitted objects,
not just the intent of the code.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from rule_list import OrderedRuleList  # noqa: E402
import run_all  # noqa: E402

LOG = []


def ok(msg):
    LOG.append("OK  " + msg)
    print(LOG[-1])


ds = load_breast_cancer()
X, y = ds.data, (ds.target == 0).astype(int)
idx = np.arange(len(y))
dev, test = train_test_split(idx, test_size=run_all.TEST_SIZE, stratify=y, random_state=run_all.SEED)
Xd, yd = X[dev], y[dev]
test_set = set(test.tolist())

# 1. locked test disjoint from development and identical to the saved list
assert test_set.isdisjoint(dev)
assert np.array_equal(np.sort(test), np.loadtxt(RES / "test_indices.txt", dtype=int)), "test split changed"
ok(f"1  development ({len(dev)}) and locked test ({len(test)}) rows are disjoint; test rows match results/test_indices.txt")

# 2. saved outer folds = regenerated folds, inside development, each dev row validated once per repeat
saved = pd.read_csv(RES / "cv_outer_folds_validation_rows.csv")
outer = RepeatedStratifiedKFold(n_splits=run_all.OUTER_SPLITS, n_repeats=run_all.OUTER_REPEATS, random_state=run_all.SEED)
splits = list(outer.split(Xd, yd))
for k, (tr, va) in enumerate(splits):
    assert set(tr).isdisjoint(va)
    assert sorted(dev[va].tolist()) == sorted(saved[saved.fold == k].dataset_row.tolist())
assert test_set.isdisjoint(saved.dataset_row)
assert (saved.groupby("dataset_row").size() == run_all.OUTER_REPEATS).all()
ok(f"2  all {len(splits)} saved outer folds regenerate exactly, contain only development rows, "
   f"and every development row is validated once per repeat")

# 3. all three methods were scored on the same 50 folds with the same validation sizes
cvm = pd.read_csv(RES / "cv_fold_metrics.csv")
per = cvm.groupby("method").apply(lambda g: tuple(zip(g.fold, g.n_val)), include_groups=False)
assert per.nunique() == 1 and len(per) == 3
assert dict(zip(cvm.fold, cvm.n_val)) == {k: len(va) for k, (_, va) in enumerate(splits)}
ok("3  baseline, tree and rule list share identical fold IDs and validation sizes (paired comparison)")

# 4. hyper-parameter search runs inside the outer training fold only
tr, va = splits[0]
gs_tree = clone(run_all.make_methods(run_all.SEED)["Decision tree (CART, Gini)"]).fit(Xd[tr], yd[tr])
assert gs_tree.best_estimator_.tree_.n_node_samples[0] == len(tr)
inner_rows = set()
for itr, iva in gs_tree.cv.split(Xd[tr], yd[tr]):
    inner_rows |= set(itr) | set(iva)
assert inner_rows == set(range(len(tr)))  # inner folds index only the outer-training rows
gs_rules = clone(run_all.make_methods(run_all.SEED)["Ordered rule list (seq. covering)"]).fit(Xd[tr], yd[tr])
covered = sum(r[2] for r in gs_rules.best_estimator_.rules_)
assert covered <= len(tr)
ok(f"4  nested tuning: refitted tree root sees {len(tr)} outer-training rows (not {len(dev)}); "
   f"inner CV folds index only those rows")

# 5. rule-list cut points come from the rows it is fitted on
half = dev[: len(dev) // 2]
m = OrderedRuleList().fit(X[half], y[half])
qs = np.linspace(0, 1, m.n_cuts + 2)[1:-1]
for j in range(X.shape[1]):
    assert np.allclose(m.cuts_[j], np.unique(np.quantile(X[half, j], qs)))
m_all = OrderedRuleList().fit(X, y)
assert any(not np.array_equal(a, b) for a, b in zip(m.cuts_, m_all.cuts_))
ok("5  rule-list quantile cut points are computed inside fit() from the training rows only "
   "(and differ when other rows are added)")

# 6. threshold scores are out-of-fold development scores and regenerate exactly
oof = pd.read_csv(RES / "threshold_oof_scores.csv")
assert test_set.isdisjoint(oof.dataset_row) and sorted(oof.dataset_row) == sorted(dev.tolist())
thr_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=run_all.SEED)
for k, (ttr, tva) in enumerate(thr_cv.split(Xd, yd)):
    assert set(oof.dataset_row[oof.threshold_cv_fold == k]) == set(dev[tva].tolist())
final = run_all.json.loads((RES / "run_record.json").read_text())["final_method"]
regen = cross_val_predict(run_all.make_methods(run_all.SEED)[final], Xd, yd, cv=thr_cv, method="predict_proba")[:, 1]
assert np.allclose(np.round(regen, 6), oof.oof_rule_score.values)
ok("6  threshold was chosen on scores for development rows only, each scored by a model fitted without that row; "
   "saved scores regenerate exactly")

# 7. K-means scaler fitted on development rows only
sc = pd.read_csv(RES / "kmeans_scaler_fit_record.csv")
assert (sc.n_rows_seen == len(dev)).all()
assert np.allclose(sc.scaler_mean, Xd.mean(axis=0)) and not np.allclose(sc.scaler_mean, X.mean(axis=0))
ok(f"7  K-means scaler saw {len(dev)} rows and its means equal the development means (not the full-data means)")

LOG.append("ALL 7 LEAKAGE CHECKS PASSED")
print(LOG[-1])
out = ROOT / "verification"
out.mkdir(exist_ok=True)
(out / "leakage_check.txt").write_text("\n".join(LOG) + "\n")
