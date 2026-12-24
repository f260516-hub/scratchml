"""Linear and logistic regression."""

import numpy as np

from scratchml.base import check_X, check_X_y, one_hot, require_fitted, softmax


class LinearRegression:
    """Ordinary least squares with optional L2 (ridge) penalty.

    solver="normal" solves the regularised normal equations directly;
    solver="gd" uses full-batch gradient descent.
    """

    def __init__(self, solver="normal", alpha=0.0, lr=0.01, epochs=1000):
        if solver not in ("normal", "gd"):
            raise ValueError("solver must be 'normal' or 'gd'")
        self.solver, self.alpha, self.lr, self.epochs = solver, alpha, lr, epochs
        self.coef_ = None
        self.intercept_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        y = y.astype(float)
        if self.solver == "normal":
            Xb = np.hstack([np.ones((len(X), 1)), X])
            reg = self.alpha * np.eye(Xb.shape[1])
            reg[0, 0] = 0.0  # never penalise the intercept
            w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y) if self.alpha else np.linalg.lstsq(
                Xb, y, rcond=None
            )[0]
            self.intercept_, self.coef_ = w[0], w[1:]
        else:
            n, d = X.shape
            w, b = np.zeros(d), 0.0
            for _ in range(self.epochs):
                err = X @ w + b - y
                self.loss_history_.append(float(np.mean(err**2)))
                w -= self.lr * (2 / n * X.T @ err + 2 * self.alpha * w)
                b -= self.lr * 2 * err.mean()
            self.coef_, self.intercept_ = w, b
        return self

    def predict(self, X):
        require_fitted(self, "coef_")
        return check_X(X) @ self.coef_ + self.intercept_


class LogisticRegression:
    """Multinomial (softmax) logistic regression trained with mini-batch gradient descent."""

    def __init__(self, lr=0.1, epochs=500, batch_size=32, alpha=1e-4, seed=0):
        self.lr, self.epochs, self.batch_size, self.alpha, self.seed = (
            lr, epochs, batch_size, alpha, seed,
        )
        self.W_ = None
        self.b_ = None
        self.classes_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("need at least two classes")
        n, d = X.shape
        k = len(self.classes_)
        rng = np.random.default_rng(self.seed)
        self.W_ = rng.normal(0, 0.01, (d, k))
        self.b_ = np.zeros(k)
        Y = one_hot(y_idx, k)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = order[start : start + self.batch_size]
                P = softmax(X[batch] @ self.W_ + self.b_)
                grad = (P - Y[batch]) / len(batch)
                self.W_ -= self.lr * (X[batch].T @ grad + self.alpha * self.W_)
                self.b_ -= self.lr * grad.sum(axis=0)
            P = softmax(X @ self.W_ + self.b_)
            self.loss_history_.append(float(-np.mean(np.log(P[np.arange(n), y_idx] + 1e-12))))
        return self

    def predict_proba(self, X):
        require_fitted(self, "W_")
        return softmax(check_X(X) @ self.W_ + self.b_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
