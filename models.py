"""
models.py -- model zoo, hyper-parameter grids and score helpers.

Models (>= 5 required; we compare 7 + baseline):
    Baseline (DummyClassifier, predicts the prior)   <- "simple baseline"
    KNN, Gaussian Naive Bayes, Decision Tree (sklearn), Random Forest,
    Logistic Regression, SVM (RBF), Scratch Gini Tree (our NumPy implementation)
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from src.scratch_algorithm import GiniDecisionTree

SEED = config.SEED


class ScratchTreeClassifier(ClassifierMixin, BaseEstimator):  # mixin FIRST (sklearn >= 1.6)
    """Thin scikit-learn adapter so our NumPy tree can sit inside a Pipeline / CV."""

    def __init__(self, max_depth=5, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        self.tree_ = GiniDecisionTree(self.max_depth, self.min_samples_split,
                                      self.min_samples_leaf).fit(X, y)
        self.classes_ = self.tree_.classes_
        return self

    def predict(self, X):
        return self.tree_.predict(X)

    def predict_proba(self, X):
        return self.tree_.predict_proba(X)


def get_models() -> dict:
    """Default-hyper-parameter models for the first comparison (before tuning)."""
    return {
        "Baseline (prior)": DummyClassifier(strategy="prior"),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        # SVC(probability=True) would run an internal 5-fold CV (5x slower); we use
        # decision_function scores instead, which is all ROC-AUC / thresholds need.
        "SVM (RBF)": SVC(kernel="rbf", random_state=SEED),
        "Scratch Gini Tree": ScratchTreeClassifier(max_depth=5),
    }


# Grids for GridSearchCV; keys are pipeline parameter names ("clf__...").
PARAM_GRIDS = {
    "KNN": {"clf__n_neighbors": [5, 11, 21, 41, 81], "clf__weights": ["uniform", "distance"]},
    "Naive Bayes": {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]},
    "Decision Tree": {"clf__max_depth": [3, 5, 7, 10, None], "clf__min_samples_leaf": [1, 10, 30]},
    "Random Forest": {"clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [1, 5, 20]},
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10]},
    "SVM (RBF)": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]},
    "Scratch Gini Tree": {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [10, 30]},
}

DISTANCE_BASED = ["KNN", "SVM (RBF)"]


# ----------------------------------------------------------------------------
# Score helpers: probabilistic models give P(churn); SVM gives a signed margin.
# ----------------------------------------------------------------------------
def has_proba(model) -> bool:
    return hasattr(model, "predict_proba")


def get_scores(model, X) -> np.ndarray:
    """Continuous score for class 1: P(churn) if available, else SVM margin."""
    if has_proba(model):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_threshold(model) -> float:
    """0.5 for probabilities, 0.0 for a signed margin."""
    return 0.5 if has_proba(model) else 0.0
