"""Custom scikit-learn-compatible estimators for IPL win-probability modeling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.preprocessing import compute_elo_win_prob


class EloBaselineClassifier(BaseEstimator, ClassifierMixin):
    """Analytical Elo probability baseline with optional scale tuning."""

    def __init__(self, scale: float = 400.0):
        self.scale = scale

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.array(list(X.columns))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        elo_diff = np.asarray(X["elo_diff"], dtype=float)
        if self.scale == 400.0:
            p1 = np.array([compute_elo_win_prob(d) for d in elo_diff], dtype=float)
        else:
            p1 = 1.0 / (1.0 + 10.0 ** (-elo_diff / self.scale))
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class SymmetricSoftEnsemble(BaseEstimator, ClassifierMixin):
    """Probability blend of diverse fitted classifiers."""

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float] | None = None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            fitted = clone(est)
            fitted.fit(X, y)
            self.fitted_estimators_.append((name, fitted))
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.array(list(X.columns))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = np.stack([est.predict_proba(X)[:, 1] for _, est in self.fitted_estimators_], axis=0)
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=float)
            w = w / w.sum()
            p1 = np.tensordot(w, probs, axes=([0], [0]))
        else:
            p1 = probs.mean(axis=0)
        p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def predict_symmetric_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Guarantee P(team1 beats team2) + P(team2 beats team1) == 1.0."""
    p_pos = model.predict_proba(X)[:, 1]
    p_neg = model.predict_proba(-X)[:, 1]
    p1 = 0.5 * (p_pos + (1.0 - p_neg))
    return np.clip(p1, 1e-6, 1.0 - 1e-6)
