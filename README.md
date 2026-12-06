# SWYNEX-Package-reproducible-forecast

**Project:** Demand Forecasting (Simulated) — Task 04: Package Reproducible Forecast  
**Program:** SWYNEX ML Engineer Internship  
**Data Notice:** All input and test datasets in this repository are **synthetic** practice data. No real customer, student, or production records are used.

---

## Objective
Package the **7-Day Moving Average** demand forecast with a **saved model configuration** (`config/model_config.json`) and **fixed inputs**, enabling deterministic reruns verified by SHA-256 checksums.

---

## Repository Structure
```text
SWYNEX-Package-reproducible-forecast/
├── config/
│   └── model_config.json              # Saved model parameters, schema rules, and reproducibility settings
├── data/
│   └── raw/
│       ├── practice-data.csv          # Fixed synthetic input (160 rows, untouched)
│       └── data-dictionary.csv        # Field definitions and units
├── src/
│   ├── run_forecast.py                # Loads config, validates data, reruns forecast, exports SHA-256 manifest
│   └── run_validation.py              # Automated validation suite (T01–T04)
├── outputs/
│   ├── forecast_predictions.csv       # 21 holdout predictions with actuals and errors
│   ├── forecast_metrics.csv           # Holdout MAE, RMSE, and MAPE summary
│   └── run_manifest.json              # SHA-256 hashes of config, input, and outputs
├── validation/
│   ├── validation-template.csv        # Recorded expected vs. observed test results
│   └── test_logs.txt                  # Console evidence log from running T01–T04
├── requirements.txt                   # Pinned minimum dependencies
├── .gitignore
└── README.md
```

---

## Tools & Setup
- **Language:** Python 3.13
- **Libraries:** `pandas`, `numpy` (listed in `requirements.txt`)

### How to Reproduce
1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Rerun the forecast from the saved configuration and verify validation tests:
   ```bash
   python src/run_forecast.py
   python src/run_validation.py
   ```

---

## Forecast Results (7-Day Chronological Holdout)
| Model | Holdout Rows | MAE | RMSE | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **7-Day Moving Average** | 21 | 3.878 | 4.380 | 11.56 |

Every run writes `outputs/run_manifest.json` containing SHA-256 hashes of `model_config.json`, `practice-data.csv`, `forecast_predictions.csv`, and `forecast_metrics.csv` to guarantee identical outputs across reruns.

---

## Assumptions, Decisions & Limitations
- **Model Selection:** Selected the **7-Day Moving Average** from Tasks 2–3 because it outperformed the Last-Value baseline across MAE, RMSE, and MAPE.
- **No Future Leakage:** `causal_shift: 1` is enforced in `config/model_config.json` so day $t$ only uses history up to day $t - 1$.
- **No Silent Imputation:** Empty files, missing values, negative units, or invalid promotion flags raise explicit `ValueError` exceptions.
- **Limitations:** Small synthetic dataset (160 rows, 21-row holdout); univariate moving average does not incorporate promotion lift or day-of-week seasonality.

---

## Validation Summary
| Test ID | Test Case | Expected | Observed | Result |
| :--- | :--- | :--- | :--- | :---: |
| **T01** | Normal input | Load `model_config.json` and generate 21 holdout predictions with finite metrics | 21 holdout rows forecast; MAE=3.878, RMSE=4.380 | PASS |
| **T02** | Missing or empty input | Raise `ValueError` for empty input without silent imputation | `ValueError: Input dataset is empty (0 rows).` | PASS |
| **T03** | Constraint violation | Raise `ValueError` when `units < 0` | `ValueError: Constraint violation: 'units' contains negative values.` | PASS |
| **T04** | Deterministic rerun reproducibility | Two independent reruns from fixed config & input produce identical SHA-256 hashes | Rerun A & B produced identical prediction and metric SHA-256 hashes | PASS |