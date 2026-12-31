# Quikr Used-Car Price Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E)
![CI](https://github.com/SirShadmehr/quikr-car-price-prediction/actions/workflows/ci.yml/badge.svg)

An end-to-end regression project for estimating used-car listing prices from Quikr-style listings. It is organized as an installable Python package with reproducible training, leakage-safe model selection, automated tests, and a command-line interface.

> **Data note:** the original CSV is not committed. Real-data results are produced only when you supply the dataset locally. CI uses synthetic fixtures and does not claim real-world model performance.

## Dataset

Put the original CSV at `data/quikr_car.csv`. Expected columns: `name`, `company`, `year`, `Price`, `kms_driven`, and `fuel_type`. The cleaner parses Indian comma grouping (e.g. `4,25,000`), kilometre suffixes, and rejects non-numeric listing text such as `Ask For Price` or malformed years. It reports removed rows and does not silently discard valid high-price listings with an arbitrary target cutoff.

## Leakage-safe methodology

1. Clean and validate listings.
2. Split once into training and final holdout test partitions.
3. Fit imputation, scaling, and one-hot encoding inside each estimator pipeline.
4. Compare Ridge, Random Forest, and Extra Trees using 5-fold shuffled CV on training data only, selecting the lowest mean MAE.
5. Refit the selected pipeline on the full training partition.
6. Evaluate the untouched holdout test set once; report MAE, RMSE, and R².

The test set is never used to select a model, tune hyperparameters, or choose a random seed. Unknown categories at inference are supported by the encoder.

## Setup

Python 3.10+:

```bash
git clone https://github.com/SirShadmehr/quikr-car-price-prediction.git
cd quikr-car-price-prediction
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"
```

Copy your CSV to `data/quikr_car.csv` and train:

```bash
quikr-car train --data data/quikr_car.csv --output-dir models
```

Generated artifacts: `models/car_price_pipeline.joblib`, `models/metrics.json`, and `models/test_predictions.csv`.

Example inference:

```bash
quikr-car predict --name "Maruti Suzuki Swift" --company Maruti --year 2019 --kms-driven 45000 --fuel-type Petrol
```

The estimate uses the dataset's currency units (INR in the published Quikr dataset) and is not a guaranteed transaction price.

## Tests

```bash
pytest -q
```

Synthetic tests cover parsing, invalid rows, duplicate removal, required columns, and inference with unseen categories. They allow CI to run without redistributing the source dataset.

## Limitations

The source dataset is small and may be old or geographically biased. Listing prices may differ from final sale prices. No real-data score is claimed until the original CSV is supplied and training is run.

## Author

**Shadmehr** · [@SirShadmehr](https://github.com/SirShadmehr)
