"""Model sanity tests for HNB and Naive Bayes."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.naive_bayes import CategoricalNB

from src import HiddenNaiveBayes, NaiveBayes


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.array(
            [
                ["sunny", "hot", "high"],
                ["sunny", "hot", "normal"],
                ["overcast", "hot", "high"],
                ["rainy", "mild", "high"],
                ["rainy", "cool", "normal"],
                ["overcast", "cool", "normal"],
                ["sunny", "mild", "high"],
                ["rainy", "mild", "normal"],
            ],
            dtype=object,
        )
        self.y = np.array(["no", "yes", "yes", "yes", "yes", "yes", "no", "yes"], dtype=object)

    def test_hnb_fit_predict_shapes(self) -> None:
        model = HiddenNaiveBayes().fit(self.X, self.y)
        predictions = model.predict(self.X)
        probabilities = model.predict_proba(self.X[:2])

        self.assertEqual(predictions.shape[0], self.X.shape[0])
        self.assertEqual(probabilities.shape, (2, len(np.unique(self.y))))
        self.assertTrue(np.all(model.cmi_ >= -1e-12))
        self.assertTrue(np.allclose(model.weights_.sum(axis=1), np.ones(model.weights_.shape[0])))

    def test_hnb_handles_single_feature(self) -> None:
        X_single = self.X[:, :1]
        model = HiddenNaiveBayes().fit(X_single, self.y)
        prediction = model.predict(np.array([["foggy"]], dtype=object))

        self.assertTrue(model._use_nb_fallback_)
        self.assertEqual(prediction.shape, (1,))

    def test_naive_bayes_matches_categorical_nb_on_training_labels(self) -> None:
        X = np.array(
            [
                [0, 1, 0],
                [1, 0, 1],
                [0, 0, 1],
                [1, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
            ]
        )
        y = np.array([0, 1, 0, 1, 0, 1])

        custom_model = NaiveBayes().fit(X, y)
        sklearn_model = CategoricalNB(alpha=1.0).fit(X, y)

        custom_predictions = custom_model.predict(X)
        sklearn_predictions = sklearn_model.predict(X)
        np.testing.assert_array_equal(custom_predictions, sklearn_predictions)


if __name__ == "__main__":
    unittest.main()
