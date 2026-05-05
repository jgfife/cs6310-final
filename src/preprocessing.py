"""Preprocessing helpers for Hidden Naive Bayes experiments.

Reference:
- Zhang, Jiang, and Su, "Hidden Naive Bayes" (AAAI 2005)
- "Experiments and Results" preprocessing paragraph (p. 4 of the PDF)

The paper preprocesses data with three high-level steps before training:
replace missing values, discretize numeric attributes into ten bins, and remove
attributes whose number of values is almost the number of examples. This module
implements that same overall workflow in Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class _ColumnTransform:
    kind: str
    fill_value: Any
    edges: np.ndarray | None


class CategoricalPreprocessor:
    """Fits a train-time preprocessing pipeline for mixed-type tabular data."""

    def __init__(self, n_bins: int = 10, useless_threshold: float = 0.95) -> None:
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2.")
        if not 0 < useless_threshold <= 1:
            raise ValueError("useless_threshold must be in (0, 1].")
        self.n_bins = int(n_bins)
        self.useless_threshold = float(useless_threshold)

    def fit(self, X: Any, y: Any | None = None) -> "CategoricalPreprocessor":
        del y
        frame = self._to_frame(X)
        n_rows = len(frame)
        if n_rows == 0:
            raise ValueError("X must contain at least one row.")

        keep_columns: list[str] = []
        transforms: dict[str, _ColumnTransform] = {}

        for column in frame.columns:
            series = frame[column]
            non_missing = series.dropna()

            numeric_series = pd.to_numeric(series, errors="coerce")
            numeric_ratio = numeric_series.notna().mean()
            is_numeric = numeric_ratio >= 0.8 and numeric_series.notna().any()
            unique_count = int(non_missing.nunique(dropna=True))

            # Paper reference: the preprocessing paragraph on p. 4 removes
            # attributes whose number of values is almost the number of examples
            # because they contribute little to classification. We apply that
            # rule to categorical/high-cardinality identifier-like columns.
            if not is_numeric and n_rows > 0:
                threshold = max(1, int(np.ceil(self.useless_threshold * n_rows)))
                if unique_count >= threshold:
                    continue

            if is_numeric:
                # Paper reference: numeric attributes are discretized with Weka's
                # unsupervised ten-bin Discretize filter (p. 4). We mirror that
                # with equal-width bins learned from the training split.
                fill_value = float(numeric_series.median())
                filled = numeric_series.fillna(fill_value)
                min_value = float(filled.min())
                max_value = float(filled.max())
                if np.isclose(min_value, max_value):
                    edges = None
                else:
                    edges = np.linspace(min_value, max_value, self.n_bins + 1)
                    edges[0] = -np.inf
                    edges[-1] = np.inf
                transforms[column] = _ColumnTransform("numeric", fill_value, edges)
            else:
                # Paper reference: missing values are replaced before training
                # (p. 4). We use the observed mode as a simple categorical
                # analogue of Weka's ReplaceMissingValues behavior.
                fill_value = self._mode_or_default(non_missing)
                transforms[column] = _ColumnTransform("categorical", fill_value, None)

            keep_columns.append(column)

        if not keep_columns:
            raise ValueError("All columns were removed during preprocessing.")

        self.columns_ = keep_columns
        self.transforms_ = transforms
        self.output_columns_ = keep_columns
        return self

    def transform(self, X: Any) -> np.ndarray:
        self._check_is_fitted()
        frame = self._to_frame(X)

        missing_columns = [column for column in self.columns_ if column not in frame.columns]
        if missing_columns:
            raise ValueError(f"X is missing expected columns: {missing_columns}")

        transformed_columns: list[np.ndarray] = []
        for column in self.columns_:
            transform = self.transforms_[column]
            series = frame[column]
            if transform.kind == "numeric":
                # Reuse the train-time bin edges so test folds are discretized
                # consistently with the paper's train/test evaluation protocol.
                numeric_series = pd.to_numeric(series, errors="coerce").fillna(transform.fill_value)
                if transform.edges is None:
                    transformed = np.zeros(len(numeric_series), dtype=int)
                else:
                    transformed = np.digitize(numeric_series.to_numpy(dtype=float), transform.edges[1:-1], right=False)
                transformed_columns.append(transformed.astype(object))
            else:
                filled = series.where(~series.isna(), transform.fill_value).astype(object)
                transformed_columns.append(filled.to_numpy(dtype=object))

        return np.column_stack(transformed_columns).astype(object)

    def fit_transform(self, X: Any, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def _to_frame(self, X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        array = np.asarray(X, dtype=object)
        if array.ndim != 2:
            raise ValueError("X must be 2D.")
        return pd.DataFrame(array, columns=[f"feature_{idx}" for idx in range(array.shape[1])])

    def _mode_or_default(self, series: pd.Series) -> Any:
        if series.empty:
            return "missing"
        mode = series.mode(dropna=True)
        if mode.empty:
            return "missing"
        return mode.iloc[0]

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "columns_") or not hasattr(self, "transforms_"):
            raise AttributeError("This CategoricalPreprocessor instance is not fitted yet.")


def preprocess(
    X: Any,
    y: Any | None = None,
    *,
    preprocessor: CategoricalPreprocessor | None = None,
    n_bins: int = 10,
    useless_threshold: float = 0.95,
) -> tuple[np.ndarray, CategoricalPreprocessor]:
    """Fit or apply the shared preprocessing pipeline.

    When no `preprocessor` is provided, a new one is fitted and returned together
    with the transformed array. When a pre-fitted preprocessor is passed, it is
    reused to transform `X`.
    """

    if preprocessor is None:
        preprocessor = CategoricalPreprocessor(
            n_bins=n_bins,
            useless_threshold=useless_threshold,
        )
        return preprocessor.fit_transform(X, y), preprocessor

    return preprocessor.transform(X), preprocessor
