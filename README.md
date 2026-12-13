# Used Car Price Prediction

Exploratory data analysis, leak-free preprocessing, and regression modeling pipeline for predicting used car prices using the Kaggle `vehicles.csv` dataset.

## Dataset
Because the raw dataset (`vehicles.csv`, ~1.1 GB) exceeds GitHub's 100 MB file limit, it is excluded from this repository.
- **Download from Kaggle:** [Used Cars Dataset (`vehicles.csv`)](<link-kaggle-cua-ban>)
- **Setup:** Download `vehicles.csv` and place it inside the `dataset/` folder (`dataset/vehicles.csv`) before running the notebooks.

## Project Structure
- `notebooks/`:
  - `01_dataset_analysis.ipynb`: Exploratory data analysis, missing value audit, and feature visualizations.
  - `02_data_preprocessing.ipynb`: Outlier filtering, 80:20 train-test split, and `ColumnTransformer` preprocessing pipeline.
  - `03_model_training.ipynb`: Model training and experimentation.
  - `04_evaluation_experiments.ipynb`: Model evaluation and comparison.
- `dataset/`: Local directory for the raw `vehicles.csv` file (ignored via `.gitignore`).
- `results/`: Exported CSV result files.
