"""CART decision tree classifier (Gini or entropy)."""

from dataclasses import dataclass

import numpy as np

from scratchml.base import check_X, check_X_y, require_fitted


@dataclass
class _Node:
    prediction: int
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _impurity(counts: np.ndarray, criterion: str) -> np.ndarray:
    """Impurity for each row of class counts."""
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    if criterion == "gini":
        return 1.0 - (p**2).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logp).sum(axis=-1)


class DecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.max_depth, self.min_samples_split, self.criterion = (
            max_depth, min_samples_split, criterion,
        )
        self.root_ = None
        self.classes_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self._k = len(self.classes_)
        self._importance = np.zeros(X.shape[1])
        self.root_ = self._grow(X, y_idx, depth=0)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total else self._importance
        return self

    def _best_split(self, X, y):
        n, d = X.shape
        parent = _impurity(np.bincount(y, minlength=self._k)[None], self.criterion)[0]
        best = (-np.inf, -1, 0.0)  # (gain, feature, threshold)
        for f in range(d):
            order = np.argsort(X[:, f], kind="stable")
            xs, ys = X[order, f], y[order]
            # Cumulative class counts give every split's left/right counts in one pass.
            left = np.cumsum(np.eye(self._k)[ys], axis=0)[:-1]
            right = left[-1] + np.eye(self._k)[ys[-1]] - left
            valid = xs[1:] != xs[:-1]
            if not valid.any():
                continue
            n_left = np.arange(1, n)
            child = (n_left * _impurity(left, self.criterion)
                     + (n - n_left) * _impurity(right, self.criterion)) / n
            gain = np.where(valid, parent - child, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best[0]:
                best = (float(gain[i]), f, float((xs[i] + xs[i + 1]) / 2))
        return best

    def _grow(self, X, y, depth):
        node = _Node(prediction=int(np.bincount(y, minlength=self._k).argmax()))
        if (
            len(np.unique(y)) == 1
            or len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node
        gain, f, t = self._best_split(X, y)
        # Zero-gain splits are allowed (XOR-like data needs them); children are always
        # strictly smaller, so growth still terminates.
        if f < 0:
            return node
        self._importance[f] += max(gain, 0.0) * len(y)
        mask = X[:, f] <= t
        node.feature, node.threshold = f, t
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_one(self, x):
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.prediction

    def predict(self, X):
        require_fitted(self, "root_")
        X = check_X(X)
        return self.classes_[np.array([self._predict_one(x) for x in X])]

    def depth(self) -> int:
        require_fitted(self, "root_")

        def walk(n):
            return 0 if n.is_leaf else 1 + max(walk(n.left), walk(n.right))

        return walk(self.root_)
