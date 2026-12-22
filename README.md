# 🚗 Quikr Car Price Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

A regression project that estimates the **price of a used car** from Quikr listing features. It follows a complete machine-learning workflow: data quality checks, cleaning, outlier handling, preprocessing with a scikit-learn pipeline, model comparison and evaluation.

> 🛠️ Built step by step, with one small improvement per day.

## 📊 Dataset

Used-car listings from Quikr: **892 raw rows, 6 columns**. After cleaning, **815 rows** remain.

| Column | Description |
|---|---|
| `name` | Car model name (shortened to the first 3 words) |
| `company` | Manufacturer |
| `year` | Year of manufacture |
| `kms_driven` | Distance driven in kilometres |
| `fuel_type` | Petrol, Diesel or LPG |
| `Price` | **Target**: listing price |

The dataset is not bundled. Place your copy at `data/quikr_car.csv`.

## 🧹 Data cleaning

- `year` contained non-year text such as `sale` or `TOUR` → kept numeric years only, converted to `int`
- `Price` contained `Ask For Price` and comma-formatted numbers (`4,25,000`) → removed those rows, converted to `int`
- `kms_driven` contained the suffix `kms`, commas and a stray `Petrol` value → extracted the number, converted to `int`
- `fuel_type` had missing values → dropped those rows
- `name` was too specific → kept the first 3 words
- One extreme price outlier (above 6,000,000) → removed

## 🤖 Modeling

- Features: `name`, `company`, `year`, `kms_driven`, `fuel_type`
- Preprocessing: `OneHotEncoder(handle_unknown="ignore")` for categorical columns inside a `ColumnTransformer`
- Everything is wrapped in a scikit-learn `Pipeline`, so the encoder is fitted on training data only
- Baseline model: Linear Regression
- Next: Random Forest, cross-validation and MAE

## 📈 Results

| Model | R² | Notes |
|---|---|---|
| Linear Regression (baseline) | ≈ 0.64 | Mean of 10 random train/test splits; single splits ranged from 0.50 to 0.72 |
| Random Forest | _TBD_ | Coming soon |

### What I learned so far

- Rare car names are often missing from the training split, so the encoder must ignore unknown categories.
- A single train/test split is unstable on a dataset this small, so cross-validation is needed for a trustworthy score.
- Linear Regression sometimes predicts negative prices, which motivates trying a tree-based model.

## 🗂️ Project structure

```
quikr-car-price-prediction/
├── data/                  # Place the input CSV here (not committed)
├── models/                # Exported model artifacts (not committed)
├── notebooks/
│   └── quikr_car.ipynb
├── reports/
│   └── figures/           # Saved charts and evaluation visuals
├── src/                   # Reusable project code
├── .gitignore
├── README.md
└── requirements.txt
```

## 🚀 Getting started

```bash
git clone https://github.com/SirShadmehr/quikr-car-price-prediction.git
cd quikr-car-price-prediction
pip install -r requirements.txt
jupyter notebook notebooks/quikr_car.ipynb
```

Put `quikr_car.csv` into the `data/` folder, then run all cells.

## 🗺️ Progress

- [x] Data loading and quality checks
- [x] Data cleaning
- [x] Outlier analysis
- [ ] Exploratory analysis and figures
- [x] Preprocessing and baseline model
- [ ] Model comparison and cross-validation
- [ ] Model export

## 👤 Author

**Shadmehr** · [@SirShadmehr](https://github.com/SirShadmehr)
