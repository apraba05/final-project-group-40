"""Classifiers that estimate P(small model correct), tuned on validation only."""

from itertools import product

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from router.features import FEATURE_SETS
from router.cost import CASCADE, PRE

C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
TREE_GRID = {"max_depth": [2, 3, 4, 6, 8], "min_samples_leaf": [5, 20, 50]}


def logistic_candidates() -> list[tuple[dict, object]]:
    """Standardised logistic regression for each regularisation strength."""
    return [({"C": c}, make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000)))
            for c in C_GRID]


def tree_candidates() -> list[tuple[dict, object]]:
    """Decision trees over the depth and leaf-size grid."""
    settings = [dict(zip(TREE_GRID, values)) for values in product(*TREE_GRID.values())]
    return [(s, DecisionTreeClassifier(random_state=42, **s)) for s in settings]


CANDIDATES = {"logreg": logistic_candidates, "tree": tree_candidates}


def feature_mode(feature_set: str) -> str:
    """Anything using the small model's output has to pay for the small model first."""
    return CASCADE if "confidence" in FEATURE_SETS[feature_set] else PRE


def predict(model: ClassifierMixin, features: np.ndarray) -> np.ndarray:
    """Probability that the small model answers correctly."""
    probabilities = model.predict_proba(features)
    if 1 not in model.classes_:
        return np.zeros(len(features))
    return probabilities[:, list(model.classes_).index(1)]


def auroc(truth: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve, or NaN when only one class is present."""
    return float(roc_auc_score(truth, scores)) if len(set(truth)) == 2 else float("nan")


def validation_score(truth: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Rank candidates by AUROC (routing is a ranking), then by Brier score."""
    area = auroc(truth, scores)
    return (0.0 if np.isnan(area) else area, -brier_score_loss(truth, scores, pos_label=1))


def fit_tuned(name: str, x_train: np.ndarray, y_train: np.ndarray,
              x_val: np.ndarray, y_val: np.ndarray) -> tuple[object, dict]:
    """Fit every candidate on train and keep the one that does best on validation."""
    if len(set(y_train)) < 2:
        return DummyClassifier(strategy="prior").fit(x_train, y_train), {}
    fitted = [(params, model.fit(x_train, y_train)) for params, model in CANDIDATES[name]()]
    params, model = max(fitted, key=lambda pair: validation_score(y_val, predict(pair[1], x_val)))
    return model, params
