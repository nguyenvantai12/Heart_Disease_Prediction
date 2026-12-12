"""Checks for preprocessing isolation, exported predictions and the demo UI."""
import json
import hashlib
import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score
from streamlit.testing.v1 import AppTest

from heart_model import DATA_DIR, ROOT, NUMERICAL_COLS, load_artifacts, prepare_training_data, transform_inputs


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Treat incompatible estimator versions as test failures.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cls.artifacts = load_artifacts()
        cls.metrics = json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))
        cls.raw = pd.read_csv(DATA_DIR / "heart.csv")

    def test_preprocessing_uses_only_training_rows(self):
        train, test, y_train, y_test, scaler, _ = prepare_training_data()
        self.assertFalse(set(train.index) & set(test.index))
        self.assertEqual(len(train) + len(test), len(self.raw))
        np.testing.assert_allclose(scaler.mean_, self.raw.loc[train.index, NUMERICAL_COLS].mean())
        np.testing.assert_allclose(train[NUMERICAL_COLS].mean(), 0, atol=1e-12)
        self.assertEqual(len(y_test), self.metrics["test_rows"])

    def test_saved_metrics_match_exported_pca_models(self):
        self.assertEqual(hashlib.sha256((DATA_DIR / "heart.csv").read_bytes()).hexdigest(),
                         self.metrics["dataset_sha256"])
        _, test, _, y_test, _, _ = prepare_training_data()
        inputs = transform_inputs(self.raw.loc[test.index], self.artifacts)
        self.assertEqual(len(self.metrics["results"]), 12)
        for name, model in self.artifacts["trained_models"].items():
            with self.subTest(model=name):
                pred = model.predict(inputs)
                result = next(r for r in self.metrics["results"] if r["model"] == name and r["method"] == "PCA")
                self.assertAlmostEqual(accuracy_score(y_test, pred), result["accuracy"])
                self.assertAlmostEqual(recall_score(y_test, pred), result["recall"])
                self.assertAlmostEqual(f1_score(y_test, pred), result["f1"])
                probabilities = model.predict_proba(inputs)
                self.assertTrue(np.isfinite(probabilities).all())
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    def test_streamlit_predicts_with_each_model(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
        self.assertFalse(app.exception)
        for name in self.artifacts["trained_models"]:
            with self.subTest(model=name):
                app.sidebar.selectbox[0].select(name).run(timeout=30)
                app.button[0].click().run(timeout=30)
                self.assertFalse(app.exception)
                self.assertTrue(any("Dự đoán: HeartDisease" in element.value for element in app.subheader))


if __name__ == "__main__":
    unittest.main()
