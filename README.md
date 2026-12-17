# Quikr Car Price Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

A regression project that estimates the **price** of a used car from Quikr listing features. It is built step by step: data quality checks, cleaning, exploratory analysis, preprocessing, model comparison, evaluation and model export.

## Project structure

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

## Dataset

The notebook expects a CSV file at:

```
data/quikr_car.csv
```

The dataset is not bundled. Target column: `Price`. Features: `name`, `company`, `year`, `kms_driven`, `fuel_type`.

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook notebooks/quikr_car.ipynb
```

## Progress

- [x] Data loading and quality checks
- [ ] Data cleaning
- [ ] Outlier analysis
- [ ] Exploratory analysis and figures
- [ ] Preprocessing and baseline model
- [ ] Model comparison and cross-validation
- [ ] Model export
