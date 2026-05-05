"""Tests for preprocessing utilities."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.preprocessing import CategoricalPreprocessor, preprocess


class PreprocessingTests(unittest.TestCase):
    def test_preprocess_fills_and_bins_data(self) -> None:
        frame = pd.DataFrame(
            {
                "numeric": [1.0, 2.5, np.nan, 4.0, 5.0],
                "category": ["a", None, "b", "a", "b"],
            }
        )

        transformed, fitted = preprocess(frame)
        self.assertEqual(transformed.shape, (5, 2))
        self.assertFalse(pd.isna(transformed).any())

        transformed_test, _ = preprocess(
            pd.DataFrame({"numeric": [3.2], "category": [None]}),
            preprocessor=fitted,
        )
        self.assertEqual(transformed_test.shape, (1, 2))

    def test_high_cardinality_column_is_removed(self) -> None:
        frame = pd.DataFrame(
            {
                "id_like": [f"id_{idx}" for idx in range(10)],
                "category": ["x", "x", "y", "y", "x", "x", "y", "x", "y", "x"],
            }
        )

        preprocessor = CategoricalPreprocessor(useless_threshold=0.9)
        transformed = preprocessor.fit_transform(frame)
        self.assertEqual(transformed.shape[1], 1)


if __name__ == "__main__":
    unittest.main()
