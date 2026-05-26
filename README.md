# Deka Credit Rating ML

Machine learning pipeline to predict **corporate credit rating buckets** for German listed firms (DAX, MDAX, SDAX). The project ingests agency ratings, enriches companies with financial and market data from Yahoo Finance, engineers credit-risk features, and trains ensemble classifiers with Optuna hyperparameter tuning.

---

## Overview

| Item | Description |
|------|-------------|
| **Task** | Multi-class classification of credit quality |
| **Universe** | ~160 firms from DAX / MDAX / SDAX |
| **Target** | Ordinal agency ratings grouped into **3** or **4** buckets (configurable) |
| **Models** | Logistic Regression, Random Forest, XGBoost, CatBoost |
| **Primary metric** | Macro F1 (suited to class imbalance) |

Rating buckets are defined in `src/config/rating_buckets.py`. Set `BUCKET_VERSION = 3` or `4` to switch between `artifacts_3bucket/` and `artifacts_4bucket/`.

---

## Pipeline

```text
Raw ratings (CSV)
    → Data ingestion
    → Data enrichment (Yahoo Finance ratios + volatility)
    → Data transformation (imputation, winsorization, encoding)
    → Model training (baseline CV → top-3 → Optuna tuning)
    → Artifacts (model, preprocessor, metrics)
    → Prediction (optional, on enriched feature rows)
```

### Components

| Stage | Module |
|-------|--------|
| Ingestion | `src/components/data_ingestion.py` |
| Enrichment | `src/components/data_enrichment.py` |
| Transformation | `src/components/data_transformation.py` |
| Training | `src/components/model_trainer.py` |
| Train pipeline | `src/pipelines/train_pipeline.py` |
| Prediction | `src/pipelines/prediction_pipeline.py` |

### Features (after enrichment)

Leverage, liquidity, profitability, cash-flow coverage, firm size, revenue growth, and 1-year stock volatility, plus categorical `sector` and `index`.

---

## Project structure

```text
deka-credit-rating-ml/
├── main.py                          # Full training pipeline entry point
├── requirements.txt
├── data/                            # Local only (gitignored) — place source CSV here
│   └── dax_mdax_sdax_ratings.csv
├── artifacts_{3,4}bucket/           # Generated outputs (gitignored)
├── logs/                            # Run logs (gitignored)
├── notebooks/
│   ├── credit_rating_eda.ipynb      # EDA & feature engineering documentation
│   └── test.ipynb                   # Model reproduction / experiments
└── src/
    ├── components/                  # Pipeline steps
    ├── config/
    │   ├── rating_buckets.py        # Bucket maps & ARTIFACT_DIR
    │   └── model_config.py          # Models & Optuna search spaces
    ├── pipelines/
    │   ├── train_pipeline.py
    │   └── prediction_pipeline.py
    ├── custom_transformers.py
    ├── utils.py
    ├── logger.py
    └── exception.py
```

---

## Setup

### 1. Clone and create a virtual environment

```bash
cd deka-credit-rating-ml
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the source dataset

Place the ratings file locally (not tracked in Git):

```text
data/dax_mdax_sdax_ratings.csv
```

Expected format: semicolon-separated (`;`), columns such as `Company_Name`, `Ticker`, `Index`, `Credit_Rating`.

---

## Usage

Run all commands from the **project root**.

### Train the full pipeline

```bash
python main.py
```

Or:

```bash
python -m src.pipelines.train_pipeline
```

This will:

1. Load and standardize `data/dax_mdax_sdax_ratings.csv`
2. Enrich via Yahoo Finance (can take several minutes)
3. Build train/test splits and preprocess features
4. Evaluate baselines, tune top models, and save the best model to `artifacts_{N}bucket/`

### Generate predictions

Input must be an **enriched** CSV with the same feature columns as `train.csv` (see `FEATURE_COLUMNS` in `prediction_pipeline.py`).

```bash
python -m src.pipelines.prediction_pipeline
```

By default, the script uses `artifacts_{N}bucket/test.csv` and writes `artifacts_{N}bucket/predictions.csv`.

To score custom data, call the pipeline from Python:

```python
from src.pipelines.prediction_pipeline import PredictionPipeline

pipeline = PredictionPipeline()
results = pipeline.predict("path/to/enriched_input.csv")
```

### Configure bucket version

Edit `src/config/rating_buckets.py`:

```python
BUCKET_VERSION = 3   # or 4
```

Re-run training so artifacts land in `artifacts_3bucket/` or `artifacts_4bucket/`.

---

## Outputs (per run)

| Artifact | Description |
|----------|-------------|
| `raw.csv` / `enriched.csv` | Intermediate datasets |
| `train.csv` / `test.csv` | Stratified splits |
| `preprocessor.pkl` | Fitted sklearn `ColumnTransformer` |
| `label_encoder.pkl` | Target bucket encoder |
| `model.pkl` | Best model after tuning |
| `final_metrics.json` | Metrics for all trained models |
| `confusion_matrices/` | Per-model confusion matrices |
| `feature_importances/` | Per-model feature importance |
| `predictions.csv` | Inference output (after prediction pipeline) |

Logs are written under `logs/` with timestamped folders.

---

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `notebooks/credit_rating_eda.ipynb` | Exploratory analysis, missing values, outliers, VIF, feature selection |
| `notebooks/test.ipynb` | Reproduce CatBoost results on saved train/test arrays |

When running notebooks from `notebooks/`, set the project root on `sys.path` or run Jupyter with the repo root as the working directory.

---

## Models and evaluation

1. **Baseline screening** — 5-fold CV with macro F1 on default hyperparameters  
2. **Top-3 selection** — Full Optuna tuning on the three best baselines  
3. **Final model** — Highest test macro F1; saved as `model.pkl`

Evaluation metrics: accuracy, precision, recall, macro F1, and macro PR-AUC.

---

## Requirements

- Python 3.10+
- Internet access for Yahoo Finance enrichment during training
- Key libraries: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `catboost`, `optuna`, `yfinance`

---

## License

Academic / internal use — add your license here if needed.
