"""Small synthetic datasets for examples and tests."""

import numpy as np


def make_blobs(n_samples=300, centers=3, n_features=2, spread=1.0, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.uniform(-10, 10, (centers, n_features))
    y = rng.integers(0, centers, n_samples)
    X = means[y] + rng.normal(0, spread, (n_samples, n_features))
    return X, y


def make_moons(n_samples=400, noise=0.1, seed=0):
    """Two interleaving half circles: not linearly separable."""
    rng = np.random.default_rng(seed)
    n = n_samples // 2
    t = rng.uniform(0, np.pi, n)
    outer = np.c_[np.cos(t), np.sin(t)]
    inner = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([outer, inner]) + rng.normal(0, noise, (2 * n, 2))
    y = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    return X, y


def make_regression(n_samples=200, n_features=3, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    coef = rng.uniform(-5, 5, n_features)
    y = X @ coef + 3.0 + rng.normal(0, noise, n_samples)
    return X, y, coef
