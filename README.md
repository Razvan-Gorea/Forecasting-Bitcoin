# Bitcoin Price Forecasting — CSC1181 Group 13

A machine learning project that forecasts Bitcoin closing prices using SARIMAX, XGBoost, and Random Forest models with lag-based feature engineering.

## Project Structure

```
.
├── coin_Bitcoin.csv       # Historical Bitcoin OHLCV dataset (2013–2021, ~2991 rows)
├── EDA.ipynb              # Exploratory Data Analysis
├── ML.ipynb               # Model training, evaluation, and forecasting
├── Report.pdf             # Written report
└── Oral Presentation.pdf  # Presentation slides
```

## Setup

### Prerequisites

- Python 3.9+
- Jupyter Notebook or JupyterLab

### Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd "Forecasting Bitcoin"
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn statsmodels scikit-learn xgboost scipy
   ```

3. Launch Jupyter:
   ```bash
   jupyter notebook
   ```

4. Open `EDA.ipynb` for exploratory analysis or `ML.ipynb` for model training.

### Running locally vs Google Colab

The notebook was originally developed on Google Colab. Two cells need to be skipped when running locally:

- **Cell 2** — mounts Google Drive (Colab-only, will error locally):
  ```python
  from google.colab import drive
  drive.mount('/content/drive')
  ```

- **Cell 3** — reads the CSV from the mounted Drive path (also skip):
  ```python
  df = pd.read_csv('/content/drive/MyDrive/coin_Bitcoin.csv')
  ```

**Cell 7** already reads from the local directory and is the one that should be used:
  ```python
  df = pd.read_csv('coin_Bitcoin.csv')
  ```

Make sure `coin_Bitcoin.csv` is in the same directory as the notebook before running.

## Dataset

`coin_Bitcoin.csv` contains daily Bitcoin market data from April 2013 to mid-2021 with the following columns:

| Column    | Description                        |
|-----------|------------------------------------|
| Date      | Timestamp (daily, 23:59:59 UTC)    |
| High      | Daily high price (USD)             |
| Low       | Daily low price (USD)              |
| Open      | Opening price (USD)                |
| Close     | Closing price (USD) — target       |
| Volume    | Trading volume                     |
| Marketcap | Total market capitalisation (USD)  |

---

## ML.ipynb — Key Components

### 1. Target Variable & Log Transformation

The model predicts `Log_Close = log(Close)` rather than raw price. This stabilises variance across the large price range (~$68 to ~$63,500) and improves model performance. Predictions are exponentiated back to USD before evaluation.

### 2. Lag Feature Engineering (`create_lag_features`)

For each of `Marketcap`, `Log_Close`, and `Volume`, the function creates shifted copies going back `N` days. For example, with `lag_size=7`, each row gets 21 extra features (`Marketcap_Lag1` … `Marketcap_Lag7`, etc.). Lag sizes tested: **2, 7, 30, 90 days**.

Rows with `NaN` from the shift are dropped, so larger lag sizes reduce the usable dataset slightly.

### 3. Train/Test Split

An 80/20 chronological split is used (`TRAIN_RATIO = 0.8`) — approximately 2393 rows for training and 598 for testing. No shuffling is applied, preserving the time-series order.

### 4. Models

| Model | Key Hyperparameters |
|-------|---------------------|
| **SARIMAX** | `order=(5,1,0)`, no seasonality assumed for Bitcoin |
| **XGBoost** | `n_estimators=300`, `max_depth=8`, `learning_rate=0.05`, `subsample=0.8` |
| **Random Forest** | `n_estimators=300`, `max_depth=10`, `min_samples_split=5` |

All three models receive the lag features as exogenous inputs (`X`) and predict `Log_Close` (`y`).

### 5. Rolling (Walk-Forward) Forecast (`build_rolling`)

Instead of a single static forecast over the entire test set, the rolling mode:
1. Forecasts the next `FORECAST_BLOCK_SIZE` days (default: 7 or 30).
2. Appends the true observed values to the training history.
3. Refits and forecasts the next block.

This simulates real-world deployment where new data arrives continuously. The history window is capped at `FORECAST_BLOCK_SIZE` rows to keep SARIMAX tractable.

### 6. Evaluation Metrics

Each model run prints **MAE** and **RMSE** on the test set (in USD, after inverse log transform):

```python
mae  = mean_absolute_error(actual, predictions)
rmse = sqrt(mean_squared_error(actual, predictions))
```

### 7. Comparison Plots (`run_multiple_lags`)

The `run_multiple_lags` function runs all four lag sizes for a given model and produces a two-panel figure:
- **Left:** Actual vs predicted price over time for each lag size.
- **Right:** Horizontal bar chart comparing MAE and RMSE across lag sizes.

Plots are saved as PNG files (e.g., `finalplot_XGBRegressor_rolling.png`).

### 8. `bundle` — End-to-End Pipeline

The `bundle` function is the main entry point that chains everything together:

```python
bundle(lag_size=7, rolling=True, FORECAST_BLOCK_SIZE=7, model=Model.xgb)
```

It handles feature creation, train/test splitting, model selection, prediction, inverse transformation, metric printing, and chart generation in one call.
