# scratchml

Classic **machine learning algorithms implemented from scratch** in Python with only NumPy, with a familiar `fit` / `predict` API and a full test suite.

The point of this library is understanding: every algorithm is short, readable and tested against known answers, including a numerical gradient check for the neural network's backpropagation.

## What's inside

| Module | Algorithms |
|---|---|
| `linear` | Linear regression (normal equation or gradient descent, optional ridge), multinomial logistic regression (mini-batch gradient descent) |
| `neural` | Multi-layer perceptron with ReLU/tanh, softmax output, manual backprop, Adam optimiser, L2 regularisation |
| `tree` | CART decision tree (Gini or entropy) with vectorised split search and feature importances |
| `neighbors` | k-nearest neighbours with uniform or distance weighting, fully vectorised distances |
| `cluster` | k-means with k-means++ initialisation and multiple restarts |
| `preprocessing` | StandardScaler, train/test split (with stratification) |
| `metrics` | Accuracy, precision/recall/F1, confusion matrix, MSE, R² |
| `datasets` | Synthetic blobs, two-moons and regression data |

## Install and test

```bash
pip install -e ".[dev]"
pytest -q
```

## Example

```python
from scratchml import MLPClassifier, StandardScaler, train_test_split
from scratchml.datasets import make_moons
from scratchml.metrics import accuracy

X, y = make_moons(n_samples=1000, noise=0.2, seed=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=True, seed=0)
scaler = StandardScaler().fit(X_train)

model = MLPClassifier(hidden=(32, 32), epochs=150).fit(scaler.transform(X_train), y_train)
print(accuracy(y_test, model.predict(scaler.transform(X_test))))
```

Compare all classifiers on a non-linear dataset:

```
$ python examples/compare_models.py
model                       accuracy      F1   train s
Logistic regression            0.883   0.883      0.06
k-NN (k=15)                    0.987   0.987      0.00
Decision tree (depth 6)        0.963   0.963      0.00
MLP (32, 32)                   0.977   0.977      0.37
```

The linear model can't bend around the two moons; the tree, k-NN and the neural network can.

## What the tests check

- Linear regression recovers the true coefficients, and gradient descent converges to the exact solution
- Backpropagation gradients match finite differences
- The MLP beats logistic regression on non-linear data
- A decision tree solves XOR; k-means recovers known clusters
- Metrics match hand-computed values; bad input raises clear errors

## Built with AI

This project was built openly with AI, as part of learning to ship real software with AI tools.

- **Aoun** chose the project, set the requirements and directs the work.
- **Claude** (Anthropic's AI assistant) designed the architecture and wrote the code, the tests and this README.
- Every feature is covered by automated tests that run on every push with GitHub Actions (see `tests/`).

The goal is not to pretend this was typed by hand. It's to show how to use AI to build something solid: give clear requirements, insist on tests, read and question the result, and keep it maintainable.

## License

MIT
