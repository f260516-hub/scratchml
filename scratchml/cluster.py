"""k-means clustering with k-means++ initialisation."""

import numpy as np

from scratchml.base import check_X, require_fitted


class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-6, n_init=5, seed=0):
        self.n_clusters, self.max_iter, self.tol, self.n_init, self.seed = (
            n_clusters, max_iter, tol, n_init, seed,
        )
        self.centers_ = None
        self.labels_ = None
        self.inertia_ = None

    def _init_centers(self, X, rng):
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, self.n_clusters):
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1 / len(X))
            centers.append(X[rng.choice(len(X), p=probs)])
        return np.array(centers)

    def _run(self, X, rng):
        centers = self._init_centers(X, rng)
        for _ in range(self.max_iter):
            d2 = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
            labels = d2.argmin(1)
            new = np.array(
                [X[labels == j].mean(0) if np.any(labels == j) else centers[j]
                 for j in range(self.n_clusters)]
            )
            shift = np.abs(new - centers).max()
            centers = new
            if shift < self.tol:
                break
        d2 = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
        labels = d2.argmin(1)
        return centers, labels, float(d2[np.arange(len(X)), labels].sum())

    def fit(self, X):
        X = check_X(X)
        if len(X) < self.n_clusters:
            raise ValueError("fewer samples than clusters")
        rng = np.random.default_rng(self.seed)
        best = min((self._run(X, rng) for _ in range(self.n_init)), key=lambda r: r[2])
        self.centers_, self.labels_, self.inertia_ = best
        return self

    def predict(self, X):
        require_fitted(self, "centers_")
        X = check_X(X)
        return ((X[:, None, :] - self.centers_[None]) ** 2).sum(-1).argmin(1)
