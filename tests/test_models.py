import numpy as np
import pytest

from scratchml import (
    DecisionTreeClassifier,
    KMeans,
    KNNClassifier,
    LinearRegression,
    LogisticRegression,
    MLPClassifier,
    StandardScaler,
    train_test_split,
)
from scratchml.base import NotFittedError
from scratchml.datasets import make_blobs, make_moons, make_regression
from scratchml.metrics import (
    accuracy,
    confusion_matrix,
    mean_squared_error,
    precision_recall_f1,
    r2_score,
)


def test_linear_regression_recovers_coefficients():
    X, y, coef = make_regression(n_samples=500, noise=0.01, seed=1)
    model = LinearRegression().fit(X, y)
    assert np.allclose(model.coef_, coef, atol=0.01)
    assert model.intercept_ == pytest.approx(3.0, abs=0.01)
    assert r2_score(y, model.predict(X)) > 0.999


def test_gradient_descent_matches_normal_equation():
    X, y, _ = make_regression(seed=2)
    exact = LinearRegression().fit(X, y)
    gd = LinearRegression(solver="gd", lr=0.05, epochs=2000).fit(X, y)
    assert np.allclose(gd.coef_, exact.coef_, atol=1e-3)
    assert gd.loss_history_[0] > gd.loss_history_[-1]


def test_ridge_shrinks_coefficients():
    X, y, _ = make_regression(seed=3)
    plain = LinearRegression().fit(X, y)
    ridge = LinearRegression(alpha=100.0).fit(X, y)
    assert np.linalg.norm(ridge.coef_) < np.linalg.norm(plain.coef_)


def test_logistic_regression_multiclass():
    X, y = make_blobs(n_samples=400, centers=3, seed=4)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=0, stratify=True)
    scaler = StandardScaler().fit(Xtr)
    model = LogisticRegression(epochs=100).fit(scaler.transform(Xtr), ytr)
    assert accuracy(yte, model.predict(scaler.transform(Xte))) > 0.95
    proba = model.predict_proba(scaler.transform(Xte))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_logistic_regression_string_labels():
    X = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
    y = np.array(["cat", "cat", "cat", "dog", "dog", "dog"])
    model = LogisticRegression(epochs=300).fit(X, y)
    assert list(model.predict([[0.05], [5.05]])) == ["cat", "dog"]


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_knn(weights):
    X, y = make_moons(noise=0.1, seed=5)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=1)
    model = KNNClassifier(k=7, weights=weights).fit(Xtr, ytr)
    assert accuracy(yte, model.predict(Xte)) > 0.95


def test_kmeans_finds_blobs():
    X, y = make_blobs(n_samples=300, centers=4, spread=0.5, seed=6)
    km = KMeans(n_clusters=4).fit(X)
    # Every true cluster should map onto exactly one found cluster.
    for c in range(4):
        assert len(np.unique(km.labels_[y == c])) == 1
    assert np.array_equal(km.predict(X), km.labels_)
    worse = KMeans(n_clusters=2).fit(X)
    assert km.inertia_ < worse.inertia_


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_tree(criterion):
    X, y = make_moons(noise=0.15, seed=7)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=2)
    tree = DecisionTreeClassifier(max_depth=6, criterion=criterion).fit(Xtr, ytr)
    assert accuracy(yte, tree.predict(Xte)) > 0.9
    assert tree.depth() <= 6
    assert tree.feature_importances_.sum() == pytest.approx(1.0)


def test_decision_tree_xor_and_overfit():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5, dtype=float)
    y = np.array([0, 1, 1, 0] * 5)
    tree = DecisionTreeClassifier().fit(X, y)
    assert accuracy(y, tree.predict(X)) == 1.0
    stump = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert stump.depth() <= 1


def test_mlp_learns_nonlinear_boundary():
    X, y = make_moons(n_samples=600, noise=0.1, seed=8)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=3)
    linear = LogisticRegression(epochs=100).fit(Xtr, ytr)
    mlp = MLPClassifier(hidden=(32, 32), epochs=150).fit(Xtr, ytr)
    assert accuracy(yte, mlp.predict(Xte)) > 0.97
    assert accuracy(yte, mlp.predict(Xte)) > accuracy(yte, linear.predict(Xte))


def test_mlp_gradient_check():
    """Compare backprop's update direction against finite differences on a tiny net."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 3))
    y = rng.integers(0, 2, 8)
    net = MLPClassifier(hidden=(4,), activation="tanh", epochs=0, alpha=0.0).fit(X, y)
    Y = np.eye(2)[y]

    def loss():
        P = net.predict_proba(X)
        return -np.mean(np.sum(Y * np.log(P), axis=1))

    zs, outs = net._forward(X)
    delta = (outs[-1] - Y) / len(X)
    analytic_W1 = outs[1].T @ delta
    W = net.weights_[1]
    numeric = np.zeros_like(W)
    h = 1e-6
    for idx in np.ndindex(W.shape):
        old = W[idx]
        W[idx] = old + h
        up = loss()
        W[idx] = old - h
        down = loss()
        W[idx] = old
        numeric[idx] = (up - down) / (2 * h)
    assert np.allclose(analytic_W1, numeric, atol=1e-6)


def test_scaler_roundtrip_and_constant_column():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    s = StandardScaler().fit(X)
    Z = s.transform(X)
    assert np.allclose(Z[:, 0].mean(), 0) and np.allclose(Z[:, 0].std(), 1)
    assert np.allclose(Z[:, 1], 0)
    assert np.allclose(s.inverse_transform(Z), X)


def test_stratified_split_preserves_ratio():
    y = np.array([0] * 80 + [1] * 20)
    X = np.arange(100).reshape(-1, 1)
    _, Xte, _, yte = train_test_split(X, y, test_size=0.25, seed=0, stratify=True)
    assert len(yte) == 25 and np.sum(yte == 1) == 5


def test_metrics():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0]
    assert accuracy(y_true, y_pred) == pytest.approx(0.6)
    assert confusion_matrix(y_true, y_pred).tolist() == [[1, 1], [1, 2]]
    p, r, f = precision_recall_f1(y_true, y_pred, average="binary")
    assert (p, r) == pytest.approx((2 / 3, 2 / 3))
    assert f == pytest.approx(2 / 3)
    assert mean_squared_error([1, 2], [1, 4]) == 2.0


def test_errors():
    with pytest.raises(NotFittedError):
        KNNClassifier().predict([[1.0]])
    with pytest.raises(ValueError):
        LinearRegression().fit([[1.0], [2.0]], [1.0])
    with pytest.raises(ValueError):
        LogisticRegression().fit([[1.0], [2.0]], [0, 0])
    with pytest.raises(ValueError):
        KMeans(n_clusters=5).fit([[1.0], [2.0]])
    with pytest.raises(ValueError):
        StandardScaler().fit([[np.nan]])
