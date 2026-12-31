"""Leakage-safe training and inference utilities for used-car prices."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price"
NUMERIC_FEATURES = ["year", "kms_driven"]
CATEGORICAL_FEATURES = ["name", "company", "fuel_type"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
COLUMN_ALIASES = {"Price": "price", "price": "price", "kms_driven": "kms_driven", "kms driven": "kms_driven"}


def _parse_number(value: Any) -> float:
    """Parse Indian comma-grouped numbers and reject non-numeric listing text."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group()) if match else np.nan


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize raw Quikr columns and return usable rows plus a cleaning report.

    No target-dependent outlier filtering is performed: extreme but valid listings
    remain visible to the model/evaluation rather than being silently discarded.
    """
    data = frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    data = data.rename(columns=COLUMN_ALIASES)
    required = {"name", "company", "year", "price", "kms_driven", "fuel_type"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    original_rows = len(data)
    for column in ("name", "company", "fuel_type"):
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    data["year"] = pd.to_numeric(data["year"].map(_parse_number), errors="coerce")
    data["price"] = pd.to_numeric(data["price"].map(_parse_number), errors="coerce")
    data["kms_driven"] = pd.to_numeric(data["kms_driven"].map(_parse_number), errors="coerce")

    valid = (
        data["name"].notna()
        & data["company"].notna()
        & data["fuel_type"].notna()
        & data["year"].between(1980, pd.Timestamp.now().year + 1)
        & data["price"].gt(0)
        & data["kms_driven"].ge(0)
    )
    data = data.loc[valid, FEATURES + [TARGET]].copy()
    data["year"] = data["year"].astype(int)
    data["kms_driven"] = data["kms_driven"].astype(float)
    data["price"] = data["price"].astype(float)
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].astype(str).str.strip()
    before_dedup = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    report = {
        "input_rows": int(original_rows),
        "invalid_rows_removed": int(original_rows - before_dedup),
        "duplicate_rows_removed": int(before_dedup - len(data)),
        "rows_after_cleaning": int(len(data)),
    }
    if len(data) < 20:
        raise ValueError(f"Only {len(data)} valid rows remain; at least 20 are required.")
    return data, report


def _build_pipeline(model: Any) -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def train_model(
    csv_path: str | Path,
    output_dir: str | Path = "models",
    test_size: float = 0.2,
    random_state: int = 42,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Select using training-only CV, evaluate the untouched holdout once, save model."""
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.1 and 0.4")
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2")
    raw = pd.read_csv(csv_path)
    data, cleaning = clean_data(raw)
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    if len(X_train) < cv_splits:
        raise ValueError("Not enough training rows for the requested cross-validation folds")

    candidates = {
        "Ridge": Ridge(alpha=10.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.9,
            random_state=random_state, n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.9,
            random_state=random_state, n_jobs=-1,
        ),
    }
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    comparison: dict[str, dict[str, float]] = {}
    best_name, best_score, best_pipeline = None, float("inf"), None
    for name, estimator in candidates.items():
        pipeline = _build_pipeline(estimator)
        scores = -cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1
        )
        mean_score = float(np.mean(scores))
        comparison[name] = {"cv_mae_mean": mean_score, "cv_mae_std": float(np.std(scores))}
        if mean_score < best_score:
            best_name, best_score, best_pipeline = name, mean_score, pipeline

    assert best_pipeline is not None and best_name is not None
    best_pipeline.fit(X_train, y_train)
    predictions = best_pipeline.predict(X_test)
    metrics = {
        "selected_model": best_name,
        "selection_metric": f"lowest mean {cv_splits}-fold training CV MAE",
        "cv_results": comparison,
        "test_metrics": {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
        },
        "data": {**cleaning, "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "features": FEATURES,
        "target": TARGET,
        "random_state": random_state,
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, destination / "car_price_pipeline.joblib")
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual_price": y_test.to_numpy(), "predicted_price": predictions}).to_csv(
        destination / "test_predictions.csv", index=False
    )
    return metrics


def load_model(model_path: str | Path = "models/car_price_pipeline.joblib") -> Pipeline:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Train it first with quikr-car train.")
    return joblib.load(path)


def predict_price(model: Pipeline, car: dict[str, Any] | pd.DataFrame) -> np.ndarray:
    """Predict one or more cars using the exact feature schema used in training."""
    frame = car.copy() if isinstance(car, pd.DataFrame) else pd.DataFrame([car])
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction features: {', '.join(sorted(missing))}")
    frame = frame[FEATURES]
    frame["year"] = pd.to_numeric(frame["year"], errors="raise")
    frame["kms_driven"] = pd.to_numeric(frame["kms_driven"], errors="raise")
    return np.maximum(model.predict(frame), 0)
