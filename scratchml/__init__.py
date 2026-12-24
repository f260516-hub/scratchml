"""scratchml: classic machine learning algorithms implemented from scratch with NumPy."""

from scratchml.cluster import KMeans
from scratchml.linear import LinearRegression, LogisticRegression
from scratchml.neighbors import KNNClassifier
from scratchml.neural import MLPClassifier
from scratchml.preprocessing import StandardScaler, train_test_split
from scratchml.tree import DecisionTreeClassifier

__version__ = "1.0.0"
__all__ = [
    "DecisionTreeClassifier",
    "KMeans",
    "KNNClassifier",
    "LinearRegression",
    "LogisticRegression",
    "MLPClassifier",
    "StandardScaler",
    "train_test_split",
]
