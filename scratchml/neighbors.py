"""k-nearest neighbours."""

import numpy as np

from scratchml.base import check_X, check_X_y, require_fitted


class KNNClassifier:
    def __init__(self, k=5, weights="uniform"):
        if k < 1:
            raise ValueError("k must be at least 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.k, self.weights = k, weights
        self.X_ = None
        self.y_ = None

    def fit(self, X, y):
        self.X_, self.y_ = check_X_y(X, y)
        self.classes_ = np.unique(self.y_)
        return self

    def predict(self, X):
        require_fitted(self, "X_")
        X = check_X(X)
        # Squared Euclidean distances, all pairs at once: |a|^2 - 2ab + |b|^2
        d2 = (X**2).sum(1)[:, None] - 2 * X @ self.X_.T + (self.X_**2).sum(1)[None, :]
        d2 = np.maximum(d2, 0)
        k = min(self.k, len(self.X_))
        nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
        preds = []
        for row, idx in enumerate(nearest):
            if self.weights == "distance":
                w = 1.0 / (np.sqrt(d2[row, idx]) + 1e-12)
            else:
                w = np.ones(k)
            scores = {c: w[self.y_[idx] == c].sum() for c in self.classes_}
            preds.append(max(scores, key=scores.get))
        return np.array(preds)
