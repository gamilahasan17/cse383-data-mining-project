"""CSE383 Fall 2026 course project - Track S (supervised classification).

Single entry point that regenerates EVERY number, table and figure used in the
report. Run from the project root:

    python src/run_all.py            # writes into results/

Protocol summary (frozen at M2, see README):
  1. Load the Breast Cancer Wisconsin (Diagnostic) data bundled with scikit-learn.
  2. Positive class = malignant (1). Stratified 80/20 split -> development / locked test.
  3. On development only: outer repeated stratified 5-fold CV (10 repeats = 50 folds)
     with the SAME folds for every method; hyper-parameters chosen by an inner
     stratified 3-fold grid search inside each outer training fold (nested CV).
  4. Final method = highest mean development MCC (pre-declared rule).
  5. Decision threshold chosen on out-of-fold development scores under a stated
     cost assumption (missed malignant FN = 5, false alarm FP = 1).
  6. Refit on all development data, evaluate ONCE on the locked test set;
     bootstrap 95% intervals on the test metrics.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rule_list import OrderedRuleList  # noqa: E402

# ----------------------------------------------------------------- configuration
SEED = 383                 # global seed (course code)
SENS_SEED = 2026           # second seed for the split-sensitivity check
TEST_SIZE = 0.20
OUTER_SPLITS, OUTER_REPEATS = 5, 10
INNER_SPLITS = 3
COST_FN, COST_FP = 5.0, 1.0          # stated domain assumption, not a universal truth
COST_RATIOS_SENS = [2.0, 5.0, 10.0]  # sensitivity of the threshold to the cost ratio
N_BOOT = 2000
THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 2)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

MCC_SCORER = make_scorer(matthews_corrcoef)


def make_methods(seed: int):
    """Baseline + two taught methods. Each is a complete learning PROCEDURE
    (grid search included) so that tuning happens inside training data only."""
    inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
    return {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Decision tree (CART, Gini)": GridSearchCV(
            DecisionTreeClassifier(criterion="gini", random_state=seed),
            {"max_depth": [1, 2, 3, 4, 5, None], "min_samples_leaf": [1, 5, 10]},
            scoring=MCC_SCORER, cv=inner, n_jobs=1,
        ),
        "Ordered rule list (seq. covering)": GridSearchCV(
            OrderedRuleList(),
            {"max_rules": [1, 2, 3, 5], "max_conditions": [1, 2, 3]},
            scoring=MCC_SCORER, cv=inner, n_jobs=1,
        ),
    }


def metrics_at(y_true, score, thr):
    y_pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, score) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Recall (sensitivity)": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC AUC": auc,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def pos_score(model, X):
    return model.predict_proba(X)[:, 1]


def best_params(model):
    return json.dumps(getattr(model, "best_params_", {}), sort_keys=True)


def nested_cv(Xd, yd, seed):
    outer = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=seed)
    rows = []
    for k, (tr, va) in enumerate(outer.split(Xd, yd)):
        for name, proto in make_methods(seed).items():
            m = clone(proto).fit(Xd[tr], yd[tr])
            r = metrics_at(yd[va], pos_score(m, Xd[va]), 0.5)
            r.update(method=name, fold=k, repeat=k // OUTER_SPLITS, n_val=len(va),
                     n_val_pos=int(yd[va].sum()), params=best_params(m))
            rows.append(r)
    return pd.DataFrame(rows)


def summarise(df):
    keys = ["MCC", "Recall (sensitivity)", "Specificity", "Precision", "F1",
            "Balanced accuracy", "Accuracy", "ROC AUC"]
    g = df.groupby("method", sort=False)[keys]
    out = g.mean().round(4).astype(str) + " ± " + g.std(ddof=1).round(4).astype(str)
    return out.reset_index()


def main():
    t0 = time.time()
    # --------------------------------------------------------------- data + card
    ds = load_breast_cancer()
    X = ds.data.astype(float)
    y = (ds.target == 0).astype(int)  # sklearn: 0 = malignant -> recode malignant = 1
    feat = list(ds.feature_names)
    data_hash = hashlib.sha256(X.tobytes() + ds.target.astype(np.int64).tobytes()).hexdigest()
    dup_rows = int(pd.DataFrame(X).duplicated().sum())
    card = {
        "name": "Breast Cancer Wisconsin (Diagnostic) - scikit-learn bundled copy of UCI WDBC",
        "loader": "sklearn.datasets.load_breast_cancer()",
        "sklearn_version": sklearn.__version__,
        "sha256_X_plus_target": data_hash,
        "n_rows": int(X.shape[0]), "n_features": int(X.shape[1]),
        "n_malignant_pos": int(y.sum()), "n_benign_neg": int((1 - y).sum()),
        "prevalence_malignant": round(float(y.mean()), 4),
        "missing_values": int(np.isnan(X).sum()),
        "exact_duplicate_feature_rows": dup_rows,
        "negative_values": int((X < 0).sum()),
        "zero_values_by_feature": {f: int((X[:, i] == 0).sum()) for i, f in enumerate(feat) if (X[:, i] == 0).any()},
    }

    # ------------------------------------------------------- locked test split
    idx = np.arange(len(y))
    dev_idx, test_idx = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    Xd, yd, Xt, yt = X[dev_idx], y[dev_idx], X[test_idx], y[test_idx]
    card.update(n_dev=len(dev_idx), n_dev_pos=int(yd.sum()), n_test=len(test_idx), n_test_pos=int(yt.sum()))
    np.savetxt(OUT / "test_indices.txt", np.sort(test_idx), fmt="%d")
    (OUT / "data_card.json").write_text(json.dumps(card, indent=2))

    # ---------------------------------------------- nested CV on development
    cv = nested_cv(Xd, yd, SEED)
    cv.to_csv(OUT / "cv_fold_metrics.csv", index=False)
    # traceability: the exact validation rows of every outer fold (training rows = rest of development)
    outer = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=SEED)
    pd.DataFrame([{"fold": k, "dataset_row": int(dev_idx[i])}
                  for k, (_, va) in enumerate(outer.split(Xd, yd)) for i in va]) \
        .to_csv(OUT / "cv_outer_folds_validation_rows.csv", index=False)
    summ = summarise(cv)
    summ.to_csv(OUT / "cv_summary.csv", index=False)

    # paired fold-wise differences (same folds -> paired comparison)
    names = list(make_methods(SEED).keys())
    piv = cv.pivot(index="fold", columns="method", values="MCC")
    pairs = []
    for a, b in [(names[1], names[2]), (names[1], names[0]), (names[2], names[0])]:
        d = piv[a] - piv[b]
        pairs.append({"comparison": f"{a} minus {b}", "mean_diff_MCC": round(d.mean(), 4),
                      "sd_diff": round(d.std(ddof=1), 4),
                      "folds_A_better": int((d > 0).sum()), "folds_tied": int((d == 0).sum()),
                      "folds_B_better": int((d < 0).sum()), "n_folds": len(d)})
    pd.DataFrame(pairs).to_csv(OUT / "cv_paired_differences.csv", index=False)

    # hyper-parameter selection frequency across outer folds
    hp = (cv[cv.method != names[0]].groupby(["method", "params"]).size()
          .rename("n_outer_folds").reset_index().sort_values(["method", "n_outer_folds"], ascending=[True, False]))
    hp.to_csv(OUT / "cv_selected_hyperparams.csv", index=False)

    # ------------------------------------------------------ split-seed sensitivity
    cv2 = nested_cv(Xd, yd, SENS_SEED)
    s2 = summarise(cv2)
    s2.insert(0, "outer_cv_seed", SENS_SEED)
    s1 = summ.copy()
    s1.insert(0, "outer_cv_seed", SEED)
    pd.concat([s1, s2])[["outer_cv_seed", "method", "MCC", "Recall (sensitivity)", "Specificity", "ROC AUC"]] \
        .to_csv(OUT / "sensitivity_cv_seed.csv", index=False)

    # ------------------------------------------------ pre-declared final choice
    mean_mcc = cv.groupby("method")["MCC"].mean()
    final_name = mean_mcc.drop(names[0]).idxmax()
    other_name = [n for n in names[1:] if n != final_name][0]

    # --------------------------- threshold on out-of-fold DEVELOPMENT scores
    thr_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_methods(SEED)[final_name], Xd, yd, cv=thr_cv, method="predict_proba")[:, 1]
    oof_fold = np.empty(len(yd), dtype=int)
    for k, (_, va) in enumerate(thr_cv.split(Xd, yd)):
        oof_fold[va] = k
    pd.DataFrame({"dataset_row": dev_idx, "threshold_cv_fold": oof_fold, "true_malignant": yd,
                  "oof_rule_score": np.round(oof, 6)}).to_csv(OUT / "threshold_oof_scores.csv", index=False)
    trows = []
    for t in THRESHOLDS:
        m = metrics_at(yd, oof, t)
        trows.append({"threshold": t, "FN": m["FN"], "FP": m["FP"], "MCC": m["MCC"],
                      "Recall (sensitivity)": m["Recall (sensitivity)"], "Specificity": m["Specificity"],
                      **{f"cost_FN{int(r)}_FP1": r * m["FN"] + m["FP"] for r in COST_RATIOS_SENS}})
    tdf = pd.DataFrame(trows)
    tdf.to_csv(OUT / "threshold_curve_dev_oof.csv", index=False)

    def pick(col):  # min cost; ties -> threshold closest to 0.5
        c = tdf[col]
        cand = tdf[c == c.min()]
        return float(cand.iloc[(cand.threshold - 0.5).abs().argsort()].threshold.iloc[0])

    chosen = {f"FN:FP = {int(r)}:1": pick(f"cost_FN{int(r)}_FP1") for r in COST_RATIOS_SENS}
    thr = chosen[f"FN:FP = {int(COST_FN)}:1"]
    pd.DataFrame([{"cost_ratio": k, "chosen_threshold": v} for k, v in chosen.items()]) \
        .to_csv(OUT / "threshold_cost_sensitivity.csv", index=False)

    # ----------------------------------------- refit on dev; ONE test evaluation
    final_models = {n: clone(p).fit(Xd, yd) for n, p in make_methods(SEED).items()}
    test_rows = []
    for n, m in final_models.items():
        s = pos_score(m, Xt)
        r = metrics_at(yt, s, 0.5)
        r.update(method=n, threshold=0.5, role="final" if n == final_name else "context only",
                 params=best_params(m))
        test_rows.append(r)
        if n == final_name and thr == 0.5:
            r["role"] = "final (pre-declared operating point; cost-selected t = 0.5)"
        elif n == final_name:
            r2 = metrics_at(yt, s, thr)
            r2.update(method=n, threshold=thr, role="final (pre-declared operating point)", params=best_params(m))
            test_rows.append(r2)
    tst = pd.DataFrame(test_rows)
    tst.to_csv(OUT / "test_metrics.csv", index=False)

    # bootstrap 95% percentile intervals for the final model at the chosen threshold
    rng = np.random.default_rng(SEED)
    fm = final_models[final_name]
    st = pos_score(fm, Xt)
    boots = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(yt), len(yt))
        if len(np.unique(yt[b])) < 2:
            continue
        boots.append(metrics_at(yt[b], st[b], thr))
    bdf = pd.DataFrame(boots)
    point = metrics_at(yt, st, thr)
    ci = [{"metric": k, "point": round(point[k], 4), "ci2.5": round(bdf[k].quantile(0.025), 4),
           "ci97.5": round(bdf[k].quantile(0.975), 4), "n_boot": len(bdf)}
          for k in ["MCC", "Recall (sensitivity)", "Specificity", "Precision", "F1", "Balanced accuracy", "ROC AUC"]]
    pd.DataFrame(ci).to_csv(OUT / "test_bootstrap_ci.csv", index=False)

    # ------------------------------------------------- failure-mode inspection
    yp = (st >= thr).astype(int)
    err = pd.DataFrame(Xt, columns=feat)
    err.insert(0, "dataset_row", test_idx)
    err.insert(1, "true", np.where(yt == 1, "malignant", "benign"))
    err.insert(2, "pred", np.where(yp == 1, "malignant", "benign"))
    err.insert(3, "score", np.round(st, 4))
    err = err[yt != yp]
    key = ["dataset_row", "true", "pred", "score", "worst radius", "worst concave points",
           "worst perimeter", "mean concave points", "worst texture", "worst area"]
    err[key].to_csv(OUT / "test_errors_final.csv", index=False)

    # -------------------------------------------- interpretable model exports
    tree = final_models[names[1]].best_estimator_
    (OUT / "final_tree_rules.txt").write_text(export_text(tree, feature_names=feat, show_weights=True))
    rl = final_models[names[2]].best_estimator_
    (OUT / "final_rule_list.txt").write_text(rl.describe(feat))
    imp = pd.DataFrame({"feature": feat, "gini_importance": tree.feature_importances_})
    imp[imp.gini_importance > 0].sort_values("gini_importance", ascending=False) \
        .to_csv(OUT / "tree_feature_importance.csv", index=False)

    # ------------------------------------------------------------------ figures
    order = names
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.boxplot([cv[cv.method == n]["MCC"] for n in order], orientation="horizontal", widths=0.5)
    ax.set_yticks(range(1, 4), ["Baseline", "Decision tree", "Rule list"])
    ax.set_xlabel("MCC on held-out outer fold (50 folds = 5-fold x 10 repeats)")
    ax.set_title("Development nested CV: MCC per outer fold")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "fig1_cv_mcc_boxplot.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for r in COST_RATIOS_SENS:
        ax.plot(tdf.threshold, tdf[f"cost_FN{int(r)}_FP1"], label=f"cost FN:FP = {int(r)}:1")
    ax.axvline(thr, ls="--", c="k", lw=1, label=f"chosen t = {thr:.2f} (5:1)")
    ax.set_xlabel(f"Threshold on {final_name} score (out-of-fold, development only)")
    ax.set_ylabel("Total cost units"); ax.legend(fontsize=10, framealpha=1); ax.grid(alpha=.3)
    ax.set_title("Threshold selection on development evidence")
    fig.tight_layout(); fig.savefig(FIG / "fig2_threshold_cost_dev.png", dpi=200); plt.close(fig)

    cm = confusion_matrix(yt, yp, labels=[1, 0])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred malignant", "pred benign"]); ax.set_yticks([0, 1], ["malignant", "benign"])
    ax.set_title(f"Locked test, t = {thr:.2f}")
    fig.tight_layout(); fig.savefig(FIG / "fig3_test_confusion.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.6))
    plot_tree(tree, feature_names=feat, class_names=["benign", "malignant"], filled=True,
              impurity=True, proportion=False, fontsize=9, label="root", ax=ax)
    fig.tight_layout(); fig.savefig(FIG / "fig4_final_tree.png", dpi=200); plt.close(fig)

    # ------------------------------- supporting K-means (development rows only)
    import supporting_kmeans
    k_best = supporting_kmeans.run(Xd, yd, feat, SEED, OUT, FIG, plt)

    # --------------------------------------------------------------- run record
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seeds": {"global": SEED, "sensitivity_outer_cv": SENS_SEED},
        "protocol": {"test_size": TEST_SIZE, "outer": f"RepeatedStratifiedKFold({OUTER_SPLITS}x{OUTER_REPEATS})",
                     "inner": f"StratifiedKFold({INNER_SPLITS}, shuffle)", "selection_metric": "MCC",
                     "threshold_cv": "StratifiedKFold(5, shuffle) out-of-fold on development",
                     "cost": {"FN": COST_FN, "FP": COST_FP}, "n_boot": N_BOOT},
        "final_method": final_name, "final_params": best_params(fm), "final_threshold": thr, "supporting_kmeans_K": k_best,
        "comparison_method": other_name, "comparison_params": best_params(final_models[other_name]),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (OUT / "run_record.json").write_text(json.dumps(env, indent=2))
    print(json.dumps(env, indent=2))
    print(summ.to_string(index=False))
    print(tst[["method", "threshold", "MCC", "Recall (sensitivity)", "Specificity", "TP", "FP", "FN", "TN"]].to_string(index=False))


if __name__ == "__main__":
    main()
