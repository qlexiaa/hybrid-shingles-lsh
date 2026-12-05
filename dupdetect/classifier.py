"""Duplicate classifier applied to LSH candidate pairs.

A logistic regression on the pair features, followed by a decision threshold
chosen on the training data to maximise F1. The threshold search counts every
training duplicate that LSH missed as a false negative, so it optimises the same
F1 that is reported on the test data.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class PairClassifier:
    def __init__(self, C: float = 1.0):
        self.C = C
        self.model = None
        self.threshold = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray, n_gold_total: int) -> "PairClassifier":
        if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
            # Degenerate candidate set: fall back to "duplicate iff all candidates are" (rare, strict LSH).
            self.model = None
            self.threshold = 1.0 if (len(y) == 0 or y.sum() == 0) else 0.0
            return self
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        self.model.fit(X, y)
        p = self.model.predict_proba(X)[:, 1]
        order = np.argsort(-p)
        tp = np.cumsum(y[order])
        k = np.arange(1, len(y) + 1)
        f1 = 2 * tp / (k + n_gold_total)  # 2TP / (2TP + FP + FN) with FP + TP = k, TP + FN = n_gold
        best = int(np.argmax(f1))
        # Place the threshold half-way to the next score to avoid ties on the boundary.
        nxt = p[order[best + 1]] if best + 1 < len(p) else 0.0
        self.threshold = (p[order[best]] + nxt) / 2
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        if self.model is None:
            return np.full(len(X), self.threshold == 0.0)
        return self.model.predict_proba(X)[:, 1] >= self.threshold

    def coefficients(self, names: list[str]) -> dict[str, float]:
        if self.model is None:
            return {}
        lr = self.model[-1]
        return dict(zip(names, lr.coef_[0]))
