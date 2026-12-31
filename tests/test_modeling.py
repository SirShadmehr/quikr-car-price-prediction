import numpy as np
import pandas as pd
import pytest

from quikr_car_price.modeling import clean_data, predict_price, train_model, _build_pipeline
from sklearn.linear_model import Ridge


def sample_data(n=40):
    return pd.DataFrame({
        "name": [f"Model {i % 5}" for i in range(n)],
        "company": ["Maker A" if i % 2 else "Maker B" for i in range(n)],
        "year": [str(2010 + i % 12) for i in range(n)],
        "Price": [f"{100000 + i * 1000:,}" for i in range(n)],
        "kms_driven": [f"{10000 + i * 500:,} kms" for i in range(n)],
        "fuel_type": ["Petrol" if i % 2 else "Diesel" for i in range(n)],
    })


def test_clean_data_parses_indian_price_and_kilometres():
    frame = sample_data()
    frame.loc[0, "Price"] = "4,25,000"
    frame.loc[0, "kms_driven"] = "1,30,000 kms"
    cleaned, report = clean_data(frame)
    assert cleaned.loc[0, "price"] == 425000
    assert cleaned.loc[0, "kms_driven"] == 130000
    assert report["rows_after_cleaning"] == len(cleaned)


def test_clean_data_drops_invalid_listing_rows_and_deduplicates():
    frame = sample_data()
    frame.loc[0, "Price"] = "Ask For Price"
    frame.loc[1, "year"] = "TOUR"
    frame.loc[2, "kms_driven"] = "Petrol"
    frame.loc[3] = frame.loc[4]
    cleaned, report = clean_data(frame)
    assert len(cleaned) == 36
    assert report["invalid_rows_removed"] == 3
    assert report["duplicate_rows_removed"] == 1


def test_clean_data_requires_expected_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_data(pd.DataFrame({"name": ["Car"]}))


def test_pipeline_can_predict_unseen_categories():
    frame = sample_data()
    cleaned, _ = clean_data(frame)
    X = cleaned[["name", "company", "fuel_type", "year", "kms_driven"]]
    y = cleaned["price"]
    model = _build_pipeline(Ridge()).fit(X, y)
    prediction = predict_price(model, {
        "name": "New Model", "company": "New Maker", "fuel_type": "Hybrid",
        "year": 2022, "kms_driven": 25000,
    })
    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0])


def test_training_writes_model_and_holdout_metrics(tmp_path):
    csv_path = tmp_path / "cars.csv"
    sample_data(60).to_csv(csv_path, index=False)
    output_dir = tmp_path / "artifacts"
    metrics = train_model(csv_path, output_dir=output_dir, cv_splits=3)
    assert metrics["selected_model"] in {"Ridge", "RandomForest", "ExtraTrees"}
    assert set(metrics["test_metrics"]) == {"mae", "rmse", "r2"}
    assert (output_dir / "car_price_pipeline.joblib").exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "test_predictions.csv").exists()
