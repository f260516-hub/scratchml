"""A multi-layer perceptron with manual backpropagation and the Adam optimiser."""

import numpy as np

from scratchml.base import check_X, check_X_y, one_hot, require_fitted, softmax

_ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
}


class MLPClassifier:
    def __init__(self, hidden=(32,), activation="relu", lr=1e-2, epochs=200,
                 batch_size=32, alpha=1e-4, seed=0):
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}")
        self.hidden, self.activation, self.lr, self.epochs = tuple(hidden), activation, lr, epochs
        self.batch_size, self.alpha, self.seed = batch_size, alpha, seed
        self.weights_ = None
        self.loss_history_ = []

    def _forward(self, X):
        act, _ = _ACTIVATIONS[self.activation]
        zs, outs = [], [X]
        for i, (W, b) in enumerate(zip(self.weights_, self.biases_)):
            z = outs[-1] @ W + b
            zs.append(z)
            outs.append(softmax(z) if i == len(self.weights_) - 1 else act(z))
        return zs, outs

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        Y = one_hot(y_idx, len(self.classes_))
        rng = np.random.default_rng(self.seed)
        sizes = [X.shape[1], *self.hidden, len(self.classes_)]
        # He initialisation keeps activations well-scaled through ReLU layers.
        self.weights_ = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.biases_ = [np.zeros(b) for b in sizes[1:]]
        params = self.weights_ + self.biases_
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps, t = 0.9, 0.999, 1e-8, 0
        _, dact = _ACTIVATIONS[self.activation]

        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                batch = order[start : start + self.batch_size]
                zs, outs = self._forward(X[batch])
                delta = (outs[-1] - Y[batch]) / len(batch)  # softmax + cross-entropy gradient
                grads_W, grads_b = [], []
                for layer in range(len(self.weights_) - 1, -1, -1):
                    grads_W.append(outs[layer].T @ delta + self.alpha * self.weights_[layer])
                    grads_b.append(delta.sum(axis=0))
                    if layer > 0:
                        delta = (delta @ self.weights_[layer].T) * dact(zs[layer - 1])
                grads = grads_W[::-1] + grads_b[::-1]
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * g * g
                    m_hat = m[i] / (1 - beta1**t)
                    v_hat = v[i] / (1 - beta2**t)
                    p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)  # in-place update
            P = self._forward(X)[1][-1]
            self.loss_history_.append(float(-np.mean(np.log(P[np.arange(len(X)), y_idx] + 1e-12))))
        return self

    def predict_proba(self, X):
        require_fitted(self, "weights_")
        return self._forward(check_X(X))[1][-1]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
