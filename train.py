"""Reproduce all 12 experiments and export the four PCA models."""
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from heart_model import DATA_DIR, CATEGORICAL_COLS, NUMERICAL_COLS, prepare_training_data


def train_project(data_dir=DATA_DIR, output_dir=DATA_DIR):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    x_train, x_test, y_train, y_test, scaler, encoders = prepare_training_data(data_dir / "heart.csv")
    correlations = x_train.corrwith(y_train).abs()
    selected_corr = correlations[correlations >= 0.1].index.tolist()
    selector = RFE(LogisticRegression(max_iter=1000, random_state=42), n_features_to_select=7)
    selector.fit(x_train, y_train)
    selected_rfe = x_train.columns[selector.support_].tolist()
    pca = PCA(n_components=0.80, random_state=42).fit(x_train)
    datasets = {
        "Correlation": (x_train[selected_corr], x_test[selected_corr]),
        "RFE": (x_train[selected_rfe], x_test[selected_rfe]),
        "PCA": (pca.transform(x_train), pca.transform(x_test)),
    }
    models = {
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }
    results, trained_models, averages = [], {}, {}
    for name, estimator in models.items():
        scores = []
        for method, (train_x, test_x) in datasets.items():
            model = clone(estimator).fit(train_x, y_train)
            pred = model.predict(test_x)
            prob = model.predict_proba(test_x)[:, list(model.classes_).index(1)]
            scores.append(accuracy_score(y_test, pred))
            results.append({
                "model": name, "method": method, "accuracy": float(scores[-1]),
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred, zero_division=0)),
                "f1": float(f1_score(y_test, pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, prob)),
                "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
            })
            if method == "PCA":
                trained_models[name] = model
        averages[name] = float(np.mean(scores))
    artifacts = {
        "scaler": scaler, "pca": pca, "le_dict": encoders,
        "trained_models": trained_models, "accuracies": averages,
        "categorical_cols": CATEGORICAL_COLS, "numerical_cols": NUMERICAL_COLS,
    }
    metrics = {
        "dataset_sha256": hashlib.sha256((data_dir / "heart.csv").read_bytes()).hexdigest(),
        "python_version": platform.python_version(), "sklearn_version": sklearn.__version__,
        "random_state": 42, "train_rows": len(y_train), "test_rows": len(y_test),
        "split": "stratified 80/20; all fitted preprocessing uses training rows only",
        "correlation_features": selected_corr, "rfe_features": selected_rfe,
        "pca_components": int(pca.n_components_),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in artifacts.items():
        joblib.dump(obj, output_dir / f"{name}.pkl")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(results).drop(columns="confusion_matrix").to_csv(output_dir / "model_comparison.csv", index=False)
    print(pd.DataFrame(results).drop(columns="confusion_matrix").to_string(index=False))
    return metrics


if __name__ == "__main__":
    train_project()
