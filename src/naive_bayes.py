"""Categorical Naive Bayes implemented from scratch with NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class _FeatureStats:
    """Stores per-feature vocabulary metadata."""

    values: np.ndarray
    value_to_index: dict[Any, int]

    @property
    def size(self) -> int:
        return int(self.values.shape[0])


class NaiveBayes:
    """Simple categorical Naive Bayes classifier with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        self.alpha = float(alpha)

    def fit(self, X: Any, y: Any) -> "NaiveBayes":
        X_array = np.asarray(X, dtype=object)
        y_array = np.asarray(y, dtype=object)

        if X_array.ndim != 2:
            raise ValueError("X must be 2D.")
        if y_array.ndim != 1:
            raise ValueError("y must be 1D.")
        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError("X and y must contain the same number of rows.")
        if X_array.shape[0] == 0:
            raise ValueError("Training data must not be empty.")

        self.n_features_in_ = X_array.shape[1]
        self.classes_, y_encoded = np.unique(y_array, return_inverse=True)
        self.n_classes_ = int(self.classes_.shape[0])

        self.feature_stats_ = [self._build_feature_stats(X_array[:, idx]) for idx in range(self.n_features_in_)]
        X_encoded = self._encode_training_matrix(X_array)
        self.n_feature_values_ = np.array([stats.size for stats in self.feature_stats_], dtype=int)

        self.class_counts_ = np.bincount(y_encoded, minlength=self.n_classes_).astype(float)
        n_samples = float(X_array.shape[0])
        self.class_priors_array_ = (self.class_counts_ + self.alpha) / (
            n_samples + self.alpha * self.n_classes_
        )
        self.class_priors_ = {
            cls: float(self.class_priors_array_[class_index])
            for class_index, cls in enumerate(self.classes_)
        }

        self.feature_class_counts_ = []
        self.feature_class_probs_ = []
        for feature_index, n_values in enumerate(self.n_feature_values_):
            counts = np.zeros((self.n_classes_, n_values), dtype=float)
            for class_index in range(self.n_classes_):
                class_mask = y_encoded == class_index
                values = X_encoded[class_mask, feature_index]
                if values.size:
                    counts[class_index] = np.bincount(values, minlength=n_values).astype(float)

            probs = (counts + self.alpha) / (
                self.class_counts_[:, np.newaxis] + self.alpha * n_values
            )
            self.feature_class_counts_.append(counts)
            self.feature_class_probs_.append(probs)

        return self

    def predict(self, X: Any) -> np.ndarray:
        log_scores = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_scores, axis=1)]

    def predict_proba(self, X: Any) -> np.ndarray:
        log_scores = self.predict_log_proba(X)
        max_log = np.max(log_scores, axis=1, keepdims=True)
        probs = np.exp(log_scores - max_log)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict_log_proba(self, X: Any) -> np.ndarray:
        self._check_is_fitted()
        X_array = np.asarray(X, dtype=object)
        if X_array.ndim == 1:
            X_array = X_array.reshape(1, -1)
        if X_array.ndim != 2:
            raise ValueError("X must be 2D.")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must contain exactly {self.n_features_in_} features, got {X_array.shape[1]}."
            )

        X_encoded = self._encode_predict_matrix(X_array)
        log_scores = np.tile(np.log(self.class_priors_array_), (X_encoded.shape[0], 1))

        for feature_index, feature_probs in enumerate(self.feature_class_probs_):
            v_feature = self.n_feature_values_[feature_index]
            default_probs = self.alpha / (self.class_counts_ + self.alpha * v_feature)
            for row_index, value_index in enumerate(X_encoded[:, feature_index]):
                probs = default_probs if value_index == -1 else feature_probs[:, value_index]
                log_scores[row_index] += np.log(np.maximum(probs, np.finfo(float).tiny))

        return log_scores

    def _build_feature_stats(self, column: np.ndarray) -> _FeatureStats:
        values = np.unique(column)
        value_to_index = {value: index for index, value in enumerate(values.tolist())}
        return _FeatureStats(values=values, value_to_index=value_to_index)

    def _encode_training_matrix(self, X: np.ndarray) -> np.ndarray:
        encoded = np.empty(X.shape, dtype=int)
        for feature_index, stats in enumerate(self.feature_stats_):
            encoded[:, feature_index] = [stats.value_to_index[value] for value in X[:, feature_index]]
        return encoded

    def _encode_predict_matrix(self, X: np.ndarray) -> np.ndarray:
        encoded = np.full(X.shape, -1, dtype=int)
        for feature_index, stats in enumerate(self.feature_stats_):
            encoded[:, feature_index] = [
                stats.value_to_index.get(value, -1) for value in X[:, feature_index]
            ]
        return encoded

    def _check_is_fitted(self) -> None:
        required_attrs = [
            "classes_",
            "class_priors_array_",
            "feature_class_probs_",
            "feature_stats_",
        ]
        for attr in required_attrs:
            if not hasattr(self, attr):
                raise AttributeError("This NaiveBayes instance is not fitted yet.")
