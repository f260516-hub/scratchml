"""Train every classifier on the two-moons dataset and print a comparison table."""

import time

from scratchml import (
    DecisionTreeClassifier,
    KNNClassifier,
    LogisticRegression,
    MLPClassifier,
    StandardScaler,
    train_test_split,
)
from scratchml.datasets import make_moons
from scratchml.metrics import accuracy, precision_recall_f1


def main():
    X, y = make_moons(n_samples=1000, noise=0.2, seed=42)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, seed=0, stratify=True)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    models = {
        "Logistic regression": LogisticRegression(epochs=100),
        "k-NN (k=15)": KNNClassifier(k=15),
        "Decision tree (depth 6)": DecisionTreeClassifier(max_depth=6),
        "MLP (32, 32)": MLPClassifier(hidden=(32, 32), epochs=150),
    }
    print(f"{'model':<26}{'accuracy':>10}{'F1':>8}{'train s':>10}")
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(Xtr, ytr)
        elapsed = time.perf_counter() - start
        pred = model.predict(Xte)
        _, _, f1 = precision_recall_f1(yte, pred)
        print(f"{name:<26}{accuracy(yte, pred):>10.3f}{f1:>8.3f}{elapsed:>10.2f}")


if __name__ == "__main__":
    main()
