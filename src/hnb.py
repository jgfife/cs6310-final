"""Hidden Naive Bayes classifier implemented from scratch with NumPy.

References:
- Zhang, Jiang, and Su, "Hidden Naive Bayes" (AAAI 2005)
- "Hidden Naive Bayes" section, Eq. 5-8 (pp. 3-4 of the PDF)
- conditional mutual information definition, Eq. 4 (p. 2)
- Laplace-smoothed estimates listed in "Experiments and Results" (p. 4)
"""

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


class HiddenNaiveBayes:
    """Scikit-learn-style Hidden Naive Bayes classifier for categorical data.

    The classifier expects discrete/categorical features. It estimates class
    priors, one-dependence conditional probabilities, conditional mutual
    information for feature pairs, and the hidden-parent weights described in
    the HNB paper.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        self.alpha = float(alpha)

    def fit(self, X: Any, y: Any) -> "HiddenNaiveBayes":
        """Fit the Hidden Naive Bayes model."""
        X_array, y_array = self._validate_fit_inputs(X, y)
        self.n_features_in_ = X_array.shape[1]
        self.classes_, y_encoded = np.unique(y_array, return_inverse=True)
        self.n_classes_ = int(self.classes_.shape[0])

        self.feature_stats_ = [self._build_feature_stats(X_array[:, idx]) for idx in range(self.n_features_in_)]
        self.n_feature_values_ = np.array([stats.size for stats in self.feature_stats_], dtype=int)
        X_encoded = self._encode_training_matrix(X_array)

        class_counts = np.bincount(y_encoded, minlength=self.n_classes_).astype(float)
        n_samples = float(X_encoded.shape[0])
        self.class_counts_ = class_counts
        # Laplace-smoothed class priors P^(c) from the paper's experimental setup
        # (p. 4), matching the notation used below Eq. 8.
        self.class_priors_array_ = (class_counts + self.alpha) / (
            n_samples + self.alpha * self.n_classes_
        )
        self.class_priors_ = {
            cls: float(self.class_priors_array_[class_index])
            for class_index, cls in enumerate(self.classes_)
        }

        # The paper estimates P^(a_i | c) and P^(a_i | a_j, c) with Laplace
        # smoothing in the "Experiments and Results" section (p. 4).
        self.feature_class_counts_ = self._compute_feature_class_counts(X_encoded, y_encoded)
        self.feature_class_probs_ = self._compute_feature_class_probs()
        # These are the one-dependence estimators P(a_i | a_j, c) used inside
        # the hidden parent mixture in Eq. 6 and in the HNB learning algorithm
        # on pp. 3-4.
        self.pair_counts_, self.cond_probs_ = self._compute_conditional_probability_tables(
            X_encoded, y_encoded
        )
        # Eq. 8 defines weights from conditional mutual information, where the
        # mutual information itself is defined by Eq. 4.
        self.cmi_ = self._compute_cmi_matrix(X_encoded, y_encoded)
        self.weights_ = self._compute_weight_matrix()

        self._use_nb_fallback_ = self.n_features_in_ == 1
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for the provided samples."""
        scores = self.predict_log_proba(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict normalized class probabilities."""
        log_scores = self.predict_log_proba(X)
        max_log = np.max(log_scores, axis=1, keepdims=True)
        stabilized = np.exp(log_scores - max_log)
        return stabilized / stabilized.sum(axis=1, keepdims=True)

    def predict_log_proba(self, X: Any) -> np.ndarray:
        """Predict log-probabilities for each class."""
        self._check_is_fitted()
        X_array = self._validate_predict_inputs(X)
        X_encoded = self._encode_predict_matrix(X_array)

        n_samples = X_encoded.shape[0]
        log_scores = np.tile(np.log(self.class_priors_array_), (n_samples, 1))

        if self._use_nb_fallback_:
            # With only one attribute there is no hidden-parent mixture from Eq. 6,
            # so we fall back to the naive Bayes factorization from Eq. 3 on p. 1.
            feature_probs = self._feature_probs_for_values(0, X_encoded[:, 0])
            log_scores += np.log(feature_probs)
            return log_scores

        for sample_index in range(n_samples):
            sample = X_encoded[sample_index]
            for class_index in range(self.n_classes_):
                for target_feature in range(self.n_features_in_):
                    # Eq. 6: P(a_i | a_hp_i, c) = sum_{j != i} W_ij * P(a_i | a_j, c)
                    hidden_parent_prob = 0.0
                    for parent_feature in range(self.n_features_in_):
                        if parent_feature == target_feature:
                            continue
                        weight = self.weights_[target_feature, parent_feature]
                        if weight == 0.0:
                            continue
                        cond_prob = self._lookup_cond_prob(
                            target_feature,
                            parent_feature,
                            sample[target_feature],
                            sample[parent_feature],
                            class_index,
                        )
                        hidden_parent_prob += weight * cond_prob

                    # Eq. 7 multiplies these hidden-parent terms across attributes;
                    # we accumulate them in log-space for numerical stability.
                    hidden_parent_prob = max(hidden_parent_prob, np.finfo(float).tiny)
                    log_scores[sample_index, class_index] += np.log(hidden_parent_prob)

        return log_scores

    def _validate_fit_inputs(self, X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        X_array = np.asarray(X, dtype=object)
        y_array = np.asarray(y, dtype=object)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array-like structure.")
        if y_array.ndim != 1:
            raise ValueError("y must be a 1D array-like structure.")
        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if X_array.shape[0] == 0:
            raise ValueError("X and y must contain at least one sample.")
        if X_array.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")

        return X_array, y_array

    def _validate_predict_inputs(self, X: Any) -> np.ndarray:
        X_array = np.asarray(X, dtype=object)
        if X_array.ndim == 1:
            X_array = X_array.reshape(1, -1)
        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array-like structure.")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must contain exactly {self.n_features_in_} features, got {X_array.shape[1]}."
            )
        return X_array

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

    def _compute_feature_class_counts(self, X_encoded: np.ndarray, y_encoded: np.ndarray) -> list[np.ndarray]:
        counts = []
        for feature_index, n_values in enumerate(self.n_feature_values_):
            feature_counts = np.zeros((self.n_classes_, n_values), dtype=float)
            for class_index in range(self.n_classes_):
                class_mask = y_encoded == class_index
                class_values = X_encoded[class_mask, feature_index]
                if class_values.size:
                    feature_counts[class_index] = np.bincount(
                        class_values, minlength=n_values
                    ).astype(float)
            counts.append(feature_counts)
        return counts

    def _compute_feature_class_probs(self) -> list[np.ndarray]:
        probs = []
        for feature_index, counts in enumerate(self.feature_class_counts_):
            n_values = self.n_feature_values_[feature_index]
            # Laplace estimate for P^(a_i | c) from the smoothing formulas on p. 4.
            smoothed = (counts + self.alpha) / (
                self.class_counts_[:, np.newaxis] + self.alpha * n_values
            )
            probs.append(smoothed)
        return probs

    def _compute_conditional_probability_tables(
        self, X_encoded: np.ndarray, y_encoded: np.ndarray
    ) -> tuple[dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]]]:
        pair_counts_store: dict[int, dict[int, np.ndarray]] = {}
        cond_probs: dict[int, dict[int, np.ndarray]] = {}
        for target_feature in range(self.n_features_in_):
            pair_counts_store[target_feature] = {}
            cond_probs[target_feature] = {}
            v_target = self.n_feature_values_[target_feature]
            for parent_feature in range(self.n_features_in_):
                if target_feature == parent_feature:
                    continue

                v_parent = self.n_feature_values_[parent_feature]
                pair_counts = np.zeros(
                    (self.n_classes_, v_parent, v_target),
                    dtype=float,
                )

                for class_index in range(self.n_classes_):
                    class_mask = y_encoded == class_index
                    target_values = X_encoded[class_mask, target_feature]
                    parent_values = X_encoded[class_mask, parent_feature]
                    for parent_value, target_value in zip(parent_values, target_values):
                        pair_counts[class_index, parent_value, target_value] += 1.0

                parent_counts = pair_counts.sum(axis=2, keepdims=True)
                # Laplace estimate for P^(a_i | a_j, c), the one-dependence term
                # used by Eq. 6 and listed explicitly in the paper on p. 4.
                pair_counts_store[target_feature][parent_feature] = pair_counts
                cond_probs[target_feature][parent_feature] = (pair_counts + self.alpha) / (
                    parent_counts + self.alpha * v_target
                )

        return pair_counts_store, cond_probs

    def _compute_cmi_matrix(self, X_encoded: np.ndarray, y_encoded: np.ndarray) -> np.ndarray:
        # Eq. 4 on p. 2 defines conditional mutual information I_P(A_i; A_j | C),
        # which the HNB section then reuses in Eq. 8 to compute W_ij.
        cmi = np.zeros((self.n_features_in_, self.n_features_in_), dtype=float)
        n_samples = float(X_encoded.shape[0])

        for left_feature in range(self.n_features_in_):
            v_left = self.n_feature_values_[left_feature]
            for right_feature in range(left_feature + 1, self.n_features_in_):
                v_right = self.n_feature_values_[right_feature]
                pair_counts = np.zeros((self.n_classes_, v_left, v_right), dtype=float)

                for class_index in range(self.n_classes_):
                    class_mask = y_encoded == class_index
                    left_values = X_encoded[class_mask, left_feature]
                    right_values = X_encoded[class_mask, right_feature]
                    for left_value, right_value in zip(left_values, right_values):
                        pair_counts[class_index, left_value, right_value] += 1.0

                class_probs = self.class_counts_ / n_samples
                cmi_value = 0.0

                for class_index in range(self.n_classes_):
                    if self.class_counts_[class_index] == 0:
                        continue

                    pair_probs_given_class = pair_counts[class_index] / self.class_counts_[class_index]
                    left_probs_given_class = (
                        self.feature_class_counts_[left_feature][class_index] / self.class_counts_[class_index]
                    )
                    right_probs_given_class = (
                        self.feature_class_counts_[right_feature][class_index] / self.class_counts_[class_index]
                    )

                    for left_value in range(v_left):
                        p_left = left_probs_given_class[left_value]
                        if p_left == 0.0:
                            continue
                        for right_value in range(v_right):
                            p_right = right_probs_given_class[right_value]
                            p_joint_given_class = pair_probs_given_class[left_value, right_value]
                            if p_right == 0.0 or p_joint_given_class == 0.0:
                                continue
                            ratio = p_joint_given_class / (p_left * p_right)
                            joint_prob = class_probs[class_index] * p_joint_given_class
                            cmi_value += joint_prob * np.log(ratio)

                cmi[left_feature, right_feature] = max(cmi_value, 0.0)
                cmi[right_feature, left_feature] = cmi[left_feature, right_feature]

        return cmi

    def _compute_weight_matrix(self) -> np.ndarray:
        # Eq. 8 normalizes each row of conditional mutual information scores into
        # the hidden-parent weights W_ij.
        weights = np.zeros_like(self.cmi_)
        if self.n_features_in_ == 1:
            return weights

        for feature_index in range(self.n_features_in_):
            row_sum = self.cmi_[feature_index].sum()
            if row_sum > 0.0:
                weights[feature_index] = self.cmi_[feature_index] / row_sum
            else:
                # The paper requires sum_{j != i} W_ij = 1 in Eq. 6. When every
                # CMI term is zero, we distribute weight uniformly across j != i.
                weights[feature_index] = np.full(self.n_features_in_, 1.0 / (self.n_features_in_ - 1))
                weights[feature_index, feature_index] = 0.0

            weights[feature_index, feature_index] = 0.0

        return weights

    def _feature_probs_for_values(self, feature_index: int, values: np.ndarray) -> np.ndarray:
        probs = np.empty((values.shape[0], self.n_classes_), dtype=float)
        v_feature = self.n_feature_values_[feature_index]
        default_probs = self.alpha / (self.class_counts_ + self.alpha * v_feature)

        for sample_index, value_index in enumerate(values):
            if value_index == -1:
                probs[sample_index] = default_probs
            else:
                probs[sample_index] = self.feature_class_probs_[feature_index][:, value_index]

        return probs

    def _lookup_cond_prob(
        self,
        target_feature: int,
        parent_feature: int,
        target_value: int,
        parent_value: int,
        class_index: int,
    ) -> float:
        v_target = self.n_feature_values_[target_feature]

        if parent_value == -1:
            return 1.0 / v_target

        table = self.cond_probs_[target_feature][parent_feature]
        if target_value == -1:
            denom = self._parent_class_count(target_feature, parent_feature, parent_value, class_index)
            return self.alpha / (denom + self.alpha * v_target)

        return float(table[class_index, parent_value, target_value])

    def _parent_class_count(
        self, target_feature: int, parent_feature: int, parent_value: int, class_index: int
    ) -> float:
        pair_counts = self.pair_counts_[target_feature][parent_feature]
        return float(pair_counts[class_index, parent_value].sum())

    def _check_is_fitted(self) -> None:
        required_attrs = [
            "classes_",
            "class_priors_array_",
            "cond_probs_",
            "cmi_",
            "weights_",
            "feature_stats_",
        ]
        for attr in required_attrs:
            if not hasattr(self, attr):
                raise AttributeError("This HiddenNaiveBayes instance is not fitted yet.")
