"""Shared preprocessing for training, notebooks and the Streamlit demo."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
CATEGORICAL_COLS = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
NUMERICAL_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
FEATURE_COLS = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
                "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"]


def prepare_training_data(csv_path=DATA_DIR / "heart.csv"):
    """Split raw rows first, then fit encoders and scaler on training rows only."""
    df = pd.read_csv(csv_path)
    if set(df.columns) != set(FEATURE_COLS + ["HeartDisease"]):
        raise ValueError("Unexpected dataset columns")
    if df.isna().any().any() or set(df["HeartDisease"].unique()) != {0, 1}:
        raise ValueError("Expected non-null data and binary HeartDisease labels")
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURE_COLS], df["HeartDisease"], test_size=0.2,
        random_state=42, stratify=df["HeartDisease"],
    )
    x_train, x_test = x_train.copy(), x_test.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        encoder = LabelEncoder().fit(x_train[col])
        x_train[col] = encoder.transform(x_train[col])
        x_test[col] = encoder.transform(x_test[col])
        encoders[col] = encoder
    scaler = StandardScaler().fit(x_train[NUMERICAL_COLS])
    # Explicit float columns avoid assigning floats into integer pandas columns.
    x_train = x_train.astype({c: float for c in NUMERICAL_COLS})
    x_test = x_test.astype({c: float for c in NUMERICAL_COLS})
    x_train[NUMERICAL_COLS] = scaler.transform(x_train[NUMERICAL_COLS])
    x_test[NUMERICAL_COLS] = scaler.transform(x_test[NUMERICAL_COLS])
    return x_train, x_test, y_train, y_test, scaler, encoders


def load_artifacts(data_dir=DATA_DIR):
    """Load only the trusted model files shipped with this project."""
    return {name: joblib.load(Path(data_dir) / f"{name}.pkl") for name in (
        "scaler", "pca", "le_dict", "trained_models", "accuracies",
        "categorical_cols", "numerical_cols",
    )}


def transform_inputs(frame, artifacts):
    frame = frame.loc[:, FEATURE_COLS].copy()
    for col in artifacts["categorical_cols"]:
        frame[col] = artifacts["le_dict"][col].transform(frame[col])
    numerical = artifacts["numerical_cols"]
    frame = frame.astype({c: float for c in numerical})
    frame[numerical] = artifacts["scaler"].transform(frame[numerical])
    return artifacts["pca"].transform(frame)
