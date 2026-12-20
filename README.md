# 🚗 Quikr Car Price Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

A regression project that estimates the **price of a used car** from Quikr listing features. The project walks through a complete machine-learning workflow: data quality checks, cleaning, outlier handling, preprocessing with a scikit-learn pipeline, model comparison, cross-validation and model export.

> 🛠️ Built step by step, one small improvement per day.

## 📊 Dataset

Used-car listings scraped from Quikr: **892 raw rows, 6 columns**. After cleaning, **815 rows** remain.

| Column | Description |
|---|---|
| `name` | Car model name (shortened to the first 3 words) |
| `company` | Manufacturer |
| `year` | Year of manufacture |
| `kms_driven` | Distance driven in kilometres |
| `fuel_type` | Petrol, Diesel or LPG |
| `Price` | **Target** – listing price |

The dataset is not bundled. Place your copy at:

```
data/quikr_car.csv
```

## 🧹 Data cleaning

The raw data is messy. These problems were found and fixed:

- `year` contained non-year text such as `sale`, `TOUR`, `150k` → kept numeric years only and converted to `int`
- `Price` contained `Ask For Price` and comma-formatted numbers (`4,25,000`) → removed those rows and converted to `int`
- `kms_driven` contained the suffix `kms`, commas, and a stray `Petrol` value → extracted the number and converted to `int`
- `fuel_type` had missing values → dropped those rows
- `name` was too specific → kept the first 3 words
- One extreme price outlier (above 6,000,000) → removed

## 🤖 Modeling

- Features: `name`, `company`, `year`, `kms_driven`, `fuel_type`
- Preprocessing: `OneHotEncoder` for categorical columns inside a `ColumnTransformer`
- Everything is wrapped in a scikit-learn `Pipeline`, so the encoder is fitted only on training data
- Train/test split: 80/20 with a fixed `random_state`
- Models compared: Linear Regression and Random Forest
- Metrics: R² and MAE, plus 5-fold cross-validation

## 📈 Results

| Model | R² (test) | MAE (test) | R² (CV mean) |
|---|---|---|---|
| Linear Regression | _TBD_ | _TBD_ | _TBD_ |
| Random Forest | _TBD_ | _TBD_ | _TBD_ |

_Fill in the numbers from the comparison table in the notebook._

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

Then put `quikr_car.csv` into the `data/` folder and run all cells.

## 🗺️ Progress

- [x] Data loading and quality checks
- [x] Data cleaning
- [x] Outlier analysis
- [ ] Exploratory analysis and figures
- [x] Preprocessing and baseline model
- [ ] Model comparison and cross-validation
- [ ] Model export

## 🔮 Ideas for next steps

- Visualize price by company, year, mileage and fuel type
- Tune Random Forest hyperparameters
- Try gradient boosting models
- Export the final pipeline with `joblib` and add a small prediction script in `src/`

## 👤 Author

**Shadmehr** – [@SirShadmehr](https://github.com/SirShadmehr)
