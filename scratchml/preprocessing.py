"""Scaling and dataset splitting."""

import numpy as np

from scratchml.base import check_X, require_fitted


class StandardScaler:
    """Rescale each feature to zero mean and unit variance."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = check_X(X)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)  # constant columns stay unchanged
        return self

    def transform(self, X):
        require_fitted(self, "mean_")
        return (check_X(X) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        require_fitted(self, "mean_")
        return check_X(X) * self.scale_ + self.mean_


def train_test_split(X, y, test_size=0.25, seed=None, stratify=False):
    """Shuffle and split arrays. With stratify=True, class proportions are preserved."""
    X, y = np.asarray(X), np.asarray(y)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(seed)
    if stratify:
        test_idx = []
        for cls in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == cls))
            test_idx.extend(idx[: max(1, round(len(idx) * test_size))])
        test_mask = np.zeros(len(y), dtype=bool)
        test_mask[test_idx] = True
        train = rng.permutation(np.flatnonzero(~test_mask))
        test = rng.permutation(np.flatnonzero(test_mask))
    else:
        idx = rng.permutation(len(y))
        n_test = max(1, round(len(y) * test_size))
        test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]
