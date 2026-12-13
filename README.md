# Used Car Price Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

Accurate valuation in the secondary automotive market is challenging due to heterogeneous vehicle configurations, non-linear depreciation curves, regional market differences, and inconsistent listing records. This project builds an end-to-end, leak-free Machine Learning regression pipeline to predict used car listing prices (`price`) from structured vehicle attributes, condition indicators, geographic metadata, and textual listing descriptions.

The workflow covers exploratory data analysis (EDA), systematic data auditing and outlier filtering, strict train-test isolation prior to feature transformation, multi-model regression training, and quantitative error evaluation.

---

## Dataset

* **Source:** Kaggle Used Cars Dataset (`vehicles.csv`) — **[Download Dataset from Kaggle](<KAGGLE_DATASET_URL>)**
* **Raw Dimensions:** `295,451` records across `41` columns (`~1.11 GB`).
* **Target Variable:** `price` (continuous numerical target in USD).
* **Cleaned Dimensions:** `285,068` valid records after removing missing/invalid target entries, extreme price outliers, and corrupted records.

> **Note on Repository Storage:** Because `vehicles.csv` (~1.11 GB) exceeds GitHub's 100 MB file size limit, the raw CSV file is excluded via `.gitignore`. To reproduce the notebooks locally, download `vehicles.csv` from the Kaggle link above and place it in `dataset/vehicles.csv`.

### Key Feature Groups (41 Raw Columns)
| Category | Representative Features | Description |
| :--- | :--- | :--- |
| **Listing & Identifiers** | `id`, `url`, `region`, `region_url`, `posting_date` | Listing metadata and regional market context |
| **Vehicle Specifications** | `year`, `manufacturer`, `model`, `cylinders`, `fuel`, `transmission`, `drive`, `size`, `type`, `paint_color` | Core mechanical, structural, and aesthetic attributes |
| **Usage & Condition** | `odometer`, `condition`, `title_status`, `VIN` | Mileage wear, physical state, and legal title status |
| **Geographic & Text** | `state`, `county`, `lat`, `long`, `description`, `image_url` | Location coordinates and unstructured seller notes |

---

## Project Structure

```text
Used_Car_Price_Prediction/
├── dataset/
│   └── vehicles.csv                     # Raw Kaggle dataset (ignored by Git; download separately)
├── notebooks/
│   ├── 01_dataset_analysis.ipynb        # Exploratory Data Analysis (EDA), missingness & distribution plots
│   ├── 02_data_preprocessing.ipynb      # Data cleaning, 80:20 split, and ColumnTransformer pipeline
│   ├── 03_model_training.ipynb          # Model training, hyperparameter tuning, and validation
│   └── 04_evaluation_experiments.ipynb  # Test-set benchmarking, residual analysis, and result export
├── results/
│   └── *.csv                            # Exported evaluation metrics and prediction comparison tables
├── .gitignore                           # Excludes raw 1.1 GB dataset and cache artifacts
└── README.md                            # Project documentation
