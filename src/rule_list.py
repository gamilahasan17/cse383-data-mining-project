"""Ordered rule-list classifier (sequential covering), CSE383 Lecture 4 style.

A transparent rule-based classifier that does NOT come from a tree:
  * Candidate conditions are single-feature thresholds  (x_j <= c)  or  (x_j > c),
    where the cut points c are quantiles learned from the TRAINING data only.
  * Rules predict the positive class (malignant = 1). They are learned one at a
    time by greedy sequential covering: grow a rule by adding the condition that
    maximises Laplace precision (tp + 1) / (covered + 2) on the not-yet-covered
    training rows, then remove the rows the rule covers and repeat.
  * Rules are evaluated IN ORDER (first matching rule fires); a default rule
    predicts the negative class. This resolves the "many rules may fire"
    problem discussed in Lecture 4 by explicit rule priority.
  * The score of a record is the Laplace precision of the rule that fires
    (a ranking score, not a calibrated probability - see Lecture 9).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class OrderedRuleList(BaseEstimator, ClassifierMixin):
    def __init__(self, max_rules=3, max_conditions=2, n_cuts=9, min_coverage=5):
        self.max_rules = max_rules
        self.max_conditions = max_conditions
        self.n_cuts = n_cuts
        self.min_coverage = min_coverage

    @staticmethod
    def _laplace(tp, cov):
        return (tp + 1.0) / (cov + 2.0)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, np.array([0, 1])):
            raise ValueError("OrderedRuleList expects binary labels {0, 1}.")
        n, d = X.shape
        qs = np.linspace(0, 1, self.n_cuts + 2)[1:-1]
        # cut points learned from the training rows only (leakage-safe inside a fold)
        self.cuts_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(d)]
        cand = [(j, op, c) for j in range(d) for c in self.cuts_[j] for op in ("<=", ">")]
        cand_masks = np.array(
            [(X[:, j] <= c) if op == "<=" else (X[:, j] > c) for j, op, c in cand]
        )  # shape (n_candidates, n)

        remaining = np.ones(n, dtype=bool)
        self.rules_ = []  # list of (conditions, laplace_precision, train_coverage, train_tp)
        for _ in range(self.max_rules):
            if (y[remaining] == 1).sum() == 0:
                break
            covered = remaining.copy()
            conds = []
            for _ in range(self.max_conditions):
                m = cand_masks & covered  # candidate coverage within current rule
                cov = m.sum(axis=1)
                tp = (m & (y == 1)).sum(axis=1)
                score = np.where(cov >= self.min_coverage, self._laplace(tp, cov), -1.0)
                best = np.lexsort((-tp, -score))[0]  # max score, ties -> more true positives
                if score[best] <= 0:
                    break
                cur_cov = covered.sum()
                cur_tp = (covered & (y == 1)).sum()
                if conds and score[best] <= self._laplace(cur_tp, cur_cov):
                    break  # adding a condition no longer improves precision
                conds.append(cand[best])
                covered = m[best]
                if tp[best] == cov[best]:
                    break  # pure rule
            if not conds:
                break
            cov_n = int(covered.sum())
            tp_n = int((covered & (y == 1)).sum())
            prec = self._laplace(tp_n, cov_n)
            if prec <= 0.5:
                break  # rule would not predict the positive class reliably
            self.rules_.append((conds, prec, cov_n, tp_n))
            remaining &= ~covered
        rest_tp = int((remaining & (y == 1)).sum())
        rest_cov = int(remaining.sum())
        self.default_score_ = self._laplace(rest_tp, rest_cov)
        self.n_features_in_ = d
        return self

    def _fire(self, X):
        """Return the Laplace score of the first rule that fires for each row."""
        scores = np.full(X.shape[0], self.default_score_)
        unassigned = np.ones(X.shape[0], dtype=bool)
        for conds, prec, _, _ in self.rules_:
            m = unassigned.copy()
            for j, op, c in conds:
                m &= (X[:, j] <= c) if op == "<=" else (X[:, j] > c)
            scores[m] = prec
            unassigned &= ~m
        return scores

    def predict_proba(self, X):
        check_is_fitted(self, "rules_")
        X = check_array(X)
        s = self._fire(X)
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def describe(self, feature_names):
        lines = []
        for i, (conds, prec, cov, tp) in enumerate(self.rules_, 1):
            txt = " AND ".join(f"{feature_names[j]} {op} {c:.4g}" for j, op, c in conds)
            lines.append(
                f"R{i}: IF {txt} THEN malignant  "
                f"[train coverage {cov}, train correct {tp}, Laplace precision {prec:.3f}]"
            )
        lines.append(f"DEFAULT: benign  [score for malignant {self.default_score_:.3f}]")
        return "\n".join(lines)
