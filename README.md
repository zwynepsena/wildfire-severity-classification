# 🌲 Wildfire Severity Classification in Turkey Using NASA FIRMS MODIS Data

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange.svg)](https://scikit-learn.org/)
[![NASA FIRMS](https://img.shields.io/badge/Data-NASA%20FIRMS%20MODIS-red.svg)](https://firms.modaps.eosdis.nasa.gov/)

## 📌 Project Overview

This project presents an end-to-end Machine Learning pipeline for predicting and classifying **Wildfire Severity in Turkey** using **NASA FIRMS MODIS Active Fire Data**, historical meteorological observations (temperature, wind speed, humidity, precipitation), and geospatial province data (`geojson`).

Wildfire severity is quantified using **Fire Radiative Power (FRP)** and categorized into multi-class severity levels:
- **Low**: FRP < 10 MW
- **Moderate**: 10 MW ≤ FRP ≤ 50 MW
- **High**: FRP > 50 MW

---

## 🗺️ Spatial & Visual Analytics

### Fire Map of Turkey
Spatiotemporal distribution of historical wildfire incidents across Turkey overlaid with log-transformed Fire Radiative Power (log1p FRP):

![Fire Map](results/fire_map.png)

### Model Comparison
Evaluation of 13 Machine Learning algorithms (Gradient Boosting, Random Forest, Neural Networks, Linear Models) ranked by **Macro F1 Score**:

![Model Comparison](results/model_comparison.png)

---

## 📊 Key Results & Visualizations

| Visual Analysis | Description |
| :--- | :--- |
| **ROC Curves** | ![ROC Curves](results/roc_curves.png) <br> Multi-class One-vs-Rest ROC performance across evaluated models. |
| **Feature Importances** | ![Feature Importance Comparison](results/feature_importance_comparison.png) <br> Top 15 drivers of fire severity (RF, XGBoost, CatBoost, Decision Tree). |
| **Confusion Matrices** | ![Confusion Matrices](results/confusion_matrices.png) <br> Confusion matrices for top-performing classifiers on test dataset. |

---

## 📁 Repository Structure

```
├── eda.py                   # Exploratory Data Analysis & Visualization Script
├── feature_engineering.py   # Feature Extraction & Spatial/Temporal Encoding
├── fetch_weather.py         # Weather Data Collection & Integration
├── modeling.py              # ML Model Training, Evaluation & Metrics Generation
├── pycaret_test.py          # AutoML Benchmarking with PyCaret
├── turkey_provinces.geojson # Spatial Province Boundary GeoJSON
├── prep/                    # Data Preprocessing Scripts
│   ├── combine.py
│   ├── dagılım.py
│   └── ildata.py
├── results/                 # Output Charts, Heatmaps & Model Summary CSV
│   ├── fire_map.png
│   ├── model_comparison.png
│   ├── roc_curves.png
│   ├── feature_importance_comparison.png
│   ├── confusion_matrices.png
│   └── model_summary.csv
└── README.md                # Project Documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites & Installation

Ensure Python 3.8+ is installed. Install required dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm catboost pycaret
```

### 2. Running Exploratory Data Analysis (EDA)

Generates spatial maps, distribution charts, and correlation heatmaps in the `results/` folder:

```bash
python eda.py
```

### 3. Training & Evaluating Models

Trains 13 classification models, generates confusion matrices, feature importance graphs, ROC curves, and exports `results/model_summary.csv`:

```bash
python modeling.py
```

---

## 📄 Data Sources & Publication

* **Satellite Data:** NASA FIRMS MODIS C6.1 Active Fire Data (Turkey region, 2020–2024).
* **Weather Data:** Daily max temperature, max wind speed, relative humidity, and precipitation.
* **Geospatial Boundaries:** `turkey_provinces.geojson`.

> **Note:** Raw CSV data files and large archives are excluded from this repository via `.gitignore` to maintain optimal repo size. 
