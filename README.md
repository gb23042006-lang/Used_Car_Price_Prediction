# Used Car Price Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Abstract & Overview

Accurately estimating the market value of a used vehicle is a central problem in automotive commerce, insurance underwriting, and financial lending. Used car prices are governed by complex interactions between vehicle age, accumulated mileage, mechanical and cosmetic condition, brand equity, geographic demand, and listing descriptions, often compounded by non-linear depreciation and noisy or incomplete records.

This project presents an end-to-end, leak-free Machine Learning regression framework for predicting used car prices (`price`) using the Kaggle used vehicles dataset (`vehicles.csv`). Starting from `295,451` raw records and `41` features, the pipeline performs exploratory data analysis, data cleaning and outlier filtering (`285,068` valid records), an `80:20` train-test split (`228,054` training and `57,014` testing samples) prior to fitting transformers, feature engineering yielding `140` model features, model training, and quantitative evaluation.

---

## Introduction & Background

The secondary automotive market has expanded rapidly alongside digital listing platforms, giving buyers and sellers access to large volumes of historical pricing and specification data. However, manual pricing or simple rule-of-thumb heuristics frequently misprice vehicles because depreciation is non-linear across model years, mileage tiers, brands, and vehicle body types.

Machine Learning regression models can learn multi-dimensional pricing patterns directly from historical data. When paired with disciplined preprocessing—especially preventing data leakage across train and test splits and handling extreme price/mileage outliers—predictive models provide consistent, data-driven valuations that support both analytical reporting and practical decision-making.

---

## Problem Statement & Objectives

### Problem Statement
Raw used-car listing datasets contain high-volume records with missing values, noisy categorical fields, extreme or erroneous prices (such as `$0` or unrealistic outliers), and high-cardinality attributes. Without systematic cleaning, leak-free preprocessing, and rigorous evaluation, regression models risk overfitting noise or producing biased price estimates.

### Project Objectives
1. **Exploratory Data Analysis (EDA):** Inspect the `41` raw columns, assess missingness and data types, and analyze how `price` relates to `odometer`, `year`, `manufacturer`, and `condition`.
2. **Data Cleaning & Leak-Free Preprocessing:** Filter invalid and extreme records down to `285,068` valid entries, split data `80:20` (`228,054` train / `57,014` test) before fitting preprocessors, and build a `ColumnTransformer` pipeline producing `140` processed features.
3. **Model Training & Benchmarking:** Train regression models on the training set and evaluate generalization performance on the held-out test set using standard regression metrics (`RMSE`, `MAE`, and `R²`).
4. **Reproducible Documentation & Artifacts:** Organize notebooks, exported CSV results, and clear documentation so the workflow can be reproduced locally while keeping the `1.1 GB` raw CSV outside Git.

---

## Dataset & Variables

* **Dataset Source:** Kaggle Used Cars Dataset (`vehicles.csv`) — **[Download Dataset from Kaggle](<KAGGLE_DATASET_URL>)**
* **Raw Dataset Size:** `295,451` rows × `41` columns (`~1.11 GB`)
* **Cleaned Dataset Size:** `285,068` valid rows
* **Train / Test Split (`80:20`):** `228,054` training rows / `57,014` testing rows
* **Processed Feature Count:** `140` features after preprocessing/encoding
* **Target Variable:** `price` (continuous numerical)

> **Why `vehicles.csv` is not in this repository:** GitHub enforces a strict `100 MB` per-file limit, while `dataset/vehicles.csv` is approximately `1.11 GB`. The file is ignored via `.gitignore` and should be downloaded manually from Kaggle into `dataset/vehicles.csv`.

### Summary of the 41 Raw Columns
| Group | Columns | Notes |
| :--- | :--- | :--- |
| **Identifiers & Listing Info** | `id`, `url`, `region`, `region_url`, `posting_date` | Record IDs, source URLs, regional market, posting timestamp |
| **Vehicle Specs** | `year`, `manufacturer`, `model`, `cylinders`, `fuel`, `transmission`, `VIN`, `drive`, `size`, `type`, `paint_color` | Model year, make/model, engine & drivetrain specs, body & color |
| **Usage & Condition** | `odometer`, `condition`, `title_status` | Mileage reading, reported condition tier, title status |
| **Location & Media** | `state`, `county`, `lat`, `long`, `description`, `image_url` | State/county, geographic coordinates, free-text listing, photo URL |

---

## Project Structure

```text
Used_Car_Price_Prediction/
├── dataset/
│   └── vehicles.csv                     # Local raw Kaggle file (~1.1 GB, ignored by Git)
├── notebooks/
│   ├── 01_dataset_analysis.ipynb        # EDA, missing values, distributions & relationship plots
│   ├── 02_data_preprocessing.ipynb      # Cleaning, 80:20 split, ColumnTransformer (140 features)
│   ├── 03_model_training.ipynb          # Model training & experimentation
│   └── 04_evaluation_experiments.ipynb  # Evaluation metrics, comparisons & result export
├── results/
│   └── *.csv                            # Exported evaluation and experiment CSV files
├── .gitignore                           # Ignores dataset/vehicles.csv, cache & checkpoints
└── README.md                            # Project documentation
````
## Data Analysis & Modeling Workflow

1. **Exploratory Data Analysis (`01_dataset_analysis.ipynb`):**
   * Prints all `41` column names and inspects missing value counts/percentages and summary statistics.
   * Examines **Price vs. Odometer** (mileage depreciation trend), **Price vs. Year** (age/model-year curve), **Price by Manufacturer** (brand-level price spread), and **Price by Condition** (condition tier differences).
2. **Preprocessing (`02_data_preprocessing.ipynb`):**
   * Cleans invalid/outlier entries to obtain `285,068` records.
   * Splits `80:20` into `228,054` train and `57,014` test sets before fitting transformations to prevent data leakage.
   * Applies preprocessing via `ColumnTransformer` to produce `140` features.
3. **Training & Evaluation (`03_model_training.ipynb`, `04_evaluation_experiments.ipynb`):**
   * Trains regression models on the training set, evaluates on the `57,014`-row test set, and saves output tables to `results/`.

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/gb23042006-lang/Used_Car_Price_Prediction.git](https://github.com/gb23042006-lang/Used_Car_Price_Prediction.git)
   cd Used_Car_Price_Prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

3. **Download `vehicles.csv` from Kaggle:**
   * Get the dataset from **[Kaggle](<KAGGLE_DATASET_URL>)**.
   * Place the file at `dataset/vehicles.csv` (`Used_Car_Price_Prediction/dataset/vehicles.csv`).

4. **Execute notebooks in order:**
   * `notebooks/01_dataset_analysis.ipynb`
   * `notebooks/02_data_preprocessing.ipynb`
   * `notebooks/03_model_training.ipynb`
   * `notebooks/04_evaluation_experiments.ipynb`

---

## Results

All evaluation tables, tuning logs, and selected configurations are stored in `model results/`:

| File | Purpose |
| :--- | :--- |
| [`test_model_comparison`](<model results/test_model_comparison.csv>) | Compares final regression performance across models on the held-out test set (`57,014` samples). |
| [`validation_model_comparison`](<model results/validation_model_comparison.csv>) | Compares candidate models on the validation set to select the best model prior to test evaluation. |
| [`validation_vs_test_comparison`](<model results/validation_vs_test_comparison.csv>) | Contrasts validation and test metrics to check generalization and potential overfitting. |
| [`hyperparameter_tuning_results`](<model results/hyperparameter_tuning_results.csv>) | Records hyperparameter search trials and tuning scores across configurations. |
| [`best_parameters`](<model results/best_parameters.json>) | Stores the optimal hyperparameter set selected after tuning. |


---

## Contributors & Acknowledgments

* **Team:** `7`
* **Dataset:** Kaggle Used Cars Dataset (`vehicles.csv`)
