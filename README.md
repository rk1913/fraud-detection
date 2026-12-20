# Intelligent Fraud Detection System

A modular, research-oriented financial transaction fraud detection system built on the **full 6,362,620-row PaySim dataset**, featuring leak-free chronological evaluation, dual feature-mode and shortcut ablation studies, SHAP explainability, SHA-256 verified versioned model bundles, a FastAPI backend with explicit environment-driven model profile selection, SQLAlchemy persistence, lightweight input drift monitoring, a 6-page Streamlit analytics dashboard, and a 30-test automated pytest suite.

> **Advisory Review Notice:** This system estimates conditional fraud probability $P(Y=1 \mid X)$ strictly for **manual fraud review assistance** — not automated account freezing or payment blocking.
>
> **Synthetic Dataset Disclaimer:** All experiments use **PaySim** (`PS_20174392719_1491204439457_log.csv`, ~471 MB), a **synthetic mobile-money simulation**. These results **do NOT establish real banking production performance**.

**Quick Navigation:** [Application Preview](#application-preview) · [Research Highlights](#research-highlights) · [Key Features](#key-features) · [Architecture](#architecture) · [Verified Results](#ml-methodology--verified-experimental-results) · [Dashboard Screenshots](#dashboard-screenshots) · [Installation](#installation--local-execution) · [API Docs](#api-documentation) · [Testing](#testing--verification)

---

## Application Preview

![Overview Dashboard](docs/images/overview.png)

## Research Highlights

- **Leak-free chronological evaluation:** Full `6,362,620`-row PaySim split strictly by hourly `step` (`[1, 323]` train / `[324, 378]` val / `[379, 743]` test), exposing a **7.6×** fraud-rate shift (`0.0575%` val → `0.4361%` test).
- **Simulator shortcut discovery:** `amount == oldbalanceOrg` accounts for **`8,018 / 8,213` frauds (`97.63%`)** vs. **`0` legitimate `TRANSFER`/`CASH_OUT` rows**, driving `PR-AUC ≈ 1.0000` even without post-transaction balances.
- **Controlled 4-way shortcut ablation:** Removing all direct & indirect balance-draining features (`REMOVE_BALANCE_DRAINING`) drops the validation champion to `PR-AUC = 0.8354` (test `PR-AUC = 0.9392`, `F1 = 0.8752`), demonstrating proxy leakage and deep-tree diagonal approximation.
- **SHA-256 verified model profiles:** Switch explicitly between `pre_transaction` (21 features), `remove_balance_draining` (17 features), and `post_settlement_log` (32 features) via `ACTIVE_MODEL_PROFILE` with no silent fallback.

---

## Key Features

- **Data Validation & Quality Auditing:** Memory-efficient loading, schema enforcement, duplicate/missing/negative/non-finite checks, merchant prefix bijection audit, and `isFlaggedFraud` leakage reporting.
- **Leak-Free Chronological Pipeline:** Strict hourly `step`-boundary 70% / 15% / 15% split (never random `train_test_split`). Excludes `isFlaggedFraud`, raw account IDs, and raw `step`.
- **Dual Feature-Mode Ablation:** Compares strictly pre-authorization features (`PRE_TRANSACTION`) against post-settlement logs (`POST_SETTLEMENT_LOG`).
- **Four-Way Shortcut Ablation:** Quantifies how PaySim simulator shortcuts (`amount == oldbalanceOrg`), proxy ratios, and deep-tree diagonal approximations inflate offline metrics.
- **Controlled Model Comparison:** Compares Logistic Regression, Decision Tree, Random Forest, XGBoost, training-only undersampling, and validation-only XGBoost tuning; selects champions and thresholds strictly on validation data before single frozen test evaluation.
- **Explainability (SHAP):** Global feature importances, sampled SHAP summary beeswarm plots, and single-transaction contribution charts with explicit non-causal disclaimers.
- **Versioned Artifact Integrity:** Self-contained joblib bundles (`estimator` + `preprocessor` + schema + threshold + metadata + drift reference stats) with SHA-256 sidecar verification.
- **FastAPI Backend:** Single JSON, batch JSON, batch CSV upload, paginated/filterable history, stored metrics, monitoring/drift summary, rate limiting, and Swagger docs. No silent model fallback on misconfiguration.
- **6-Page Streamlit Dashboard:** Overview, Transaction Analysis, Batch Analysis, Transaction History, Model Performance, and Model Explainability — all talking strictly to FastAPI with live warning banners and graceful offline error handling.
- **Database Abstraction:** SQLAlchemy 2.0 on SQLite locally with zero-code-change upgrade path to PostgreSQL via `DATABASE_URL`.

---

## Architecture

```mermaid
flowchart LR
    Data["PaySim CSV\n(6.36M rows, excluded from Git)"] --> Val["Validation & EDA\n(src/data/, src/evaluation/)"]
    Val --> Split["Chronological Split\n(step 1..323 / 324..378 / 379..743)"]
    Split --> Exp["Controlled Experiments\n& Shortcut Ablation\n(src/training/)"]
    Exp --> Art["SHA-256 Verified Bundles\n(pre_transaction / remove_balance_draining /\npost_settlement_log)"]
    UI["Streamlit Dashboard\n(6 pages)"] -->|HTTP JSON / CSV| API["FastAPI Backend\n(ACTIVE_MODEL_PROFILE)"]
    Art -->|Explicit load, no silent switch| API
    API -->|SQLAlchemy 2.0| DB[("SQLite (local)\nPostgreSQL (prod upgrade)")]
    API --> Mon["Latency & Input Drift Monitor"]
```

---

## Technology Stack

- **ML & Data:** Python 3.11, NumPy, Pandas, SciPy, Scikit-learn, XGBoost, Imbalanced-learn, SHAP, Joblib
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Backend:** FastAPI, Pydantic v2, pydantic-settings, Uvicorn
- **Frontend:** Streamlit
- **Database:** SQLAlchemy 2.0 (SQLite locally; PostgreSQL-ready)
- **Testing:** Pytest, HTTPX
- **Deployment Prep:** Render native Python runtime (`render.yaml`), Streamlit Community Cloud (`.streamlit/config.toml`)

See [docs/reproducibility.md](docs/reproducibility.md) for exact verified library versions.

---

## Dataset Description (PaySim)

- **Source:** https://www.kaggle.com/datasets/ealaxi/paysim1 (`PS_20174392719_1491204439457_log.csv`, `493,534,783` bytes) — **not committed to Git** (excluded in `.gitignore`).
- **Verified Integrity:** `6,362,620` rows × `11` columns, `0` missing values, `0` duplicates, `0` negative or non-finite values.
- **Class Imbalance:** `8,213` fraudulent (`0.1291%`) vs. `6,354,407` legitimate (`99.8709%`).
- **Fraud by Type:** 100% of fraud occurs in `CASH_OUT` (`4,116`, `0.1840%`) and `TRANSFER` (`4,097`, `0.7688%`); `0` fraud in `PAYMENT`, `CASH_IN`, and `DEBIT`.
- **`isFlaggedFraud` Audit:** `TP=16`, `FP=0`, `FN=8,197`, `TN=6,354,407` — excluded from all model features across 3 independent layers to prevent leakage.
- **Merchant Bijection:** `type == "PAYMENT"` matches `nameDest.startswith("M")` with `0` mismatches (`2,151,495/2,151,495` merchant rows record zero destination balance).

---

## ML Methodology & Verified Experimental Results

### Shared Chronological Split & Temporal Distribution Shift

| Partition | Rows | Fraud Count | Fraud Rate | Step Range |
| --- | ---: | ---: | ---: | --- |
| Train (70%) | `4,463,587` | `3,643` | `0.0816%` | `[1, 323]` |
| Validation (15%) | `980,416` | `564` | `0.0575%` | `[324, 378]` |
| Test (15%, Frozen) | `918,617` | `4,006` | **`0.4361%`** | `[379, 743]` |

Test fraud prevalence (`0.4361%`) is **5.3× train** and **7.6× validation**. Because PR-AUC depends directly on class prevalence, test PR-AUC can exceed validation PR-AUC even at similar false-positive rates.

### Feature-Mode Ablation (`PRE_TRANSACTION` vs `POST_SETTLEMENT_LOG`)

Full report: [reports/feature_mode_ablation.md](reports/feature_mode_ablation.md)

| Metric | `PRE_TRANSACTION` (21 features) | `POST_SETTLEMENT_LOG` (32 features) | Delta (Post - Pre) |
| --- | ---: | ---: | ---: |
| Champion (val-only) | `logistic_regression_balanced` | `decision_tree_balanced` | — |
| Frozen Threshold (val-only) | `0.9400` | `0.9999` | `+0.0599` |
| **Test PR-AUC** | `1.0000` (`0.999973`) | `0.9985` (`0.998508`) | `-0.0015` |
| Test ROC-AUC | `1.0000` | `0.9992` (`0.999199`) | `-0.0008` |
| Test Precision | `1.0000` | `1.0000` | `+0.0000` |
| Test Recall | `0.9978` (`0.997753`) | `0.9953` (`0.995257`) | `-0.0025` |
| Test F1 | `0.9989` (`0.998875`) | `0.9976` (`0.997623`) | `-0.0013` |
| Test FPR | `0.000000` | `0.000000` | `+0.000000` |
| Test Brier Score | `0.000229` | `0.000195` | `-0.000034` |
| Confusion Matrix (`TN/FP/FN/TP`) | `914,611 / 0 / 9 / 3,997` | `914,611 / 0 / 19 / 3,987` | — |

### Four-Way `PRE_TRANSACTION` Shortcut Ablation Findings

Full report: [reports/shortcut_ablation.md](reports/shortcut_ablation.md)

| Experiment | Features | Champion (val-only) | Val PR-AUC | Frozen Thr | Test PR-AUC (Δ) | Test ROC-AUC | Test P | Test R | Test F1 (Δ) | Test Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BASELINE` | 21 | `logistic_regression_balanced` | `1.0000` | `0.94` | `1.0000` (`+0.0000`) | `1.0000` | `1.0000` | `0.9978` | `0.9989` (`+0.0000`) | `0.000229` |
| `REMOVE_FULL_BALANCE_MATCH` | 20 | `random_forest_balanced` | `1.0000` | `0.57` | `1.0000` (`+0.0000`) | `1.0000` | `0.9998` | `0.9993` | `0.9995` (`+0.0006`) | `0.000029` |
| `REMOVE_BALANCE_DRAINING` | 17 | `xgboost_weighted` | `0.8354` | `0.99` | **`0.9392`** (`-0.0607`) | `0.9994` | `0.9573` | `0.8060` | **`0.8752`** (`-0.1237`) | `0.005905` |
| `STRICT_PRE_TRANSACTION` | 11 | `xgboost_weighted` | `0.8378` | `0.99` | **`0.9411`** (`-0.0589`) | `0.9995` | `0.9658` | `0.7903` | **`0.8693`** (`-0.1296`) | `0.006382` |

**Key research discoveries:**
1. **Explicit PaySim shortcut:** `amount == oldbalanceOrg` (within `$0.01`, `oldbalanceOrg > 0`) occurs in **`8,018 / 8,213` frauds (`97.63%`)**, only **`1 / 6,354,407` legitimate rows**, and **`0` legitimate `TRANSFER`/`CASH_OUT` rows**.
2. **Proxy leakage bypasses naive ablation:** Dropping only `amount_equals_old_balance_org` collapsed `logistic_regression_balanced` (`val PR-AUC`: `1.0000` → `0.6093`), but `random_forest_balanced` stayed at `1.0000` by exploiting `amount_to_old_balance_org_ratio` (`33.83%` importance) and `amount_exceeds_old_balance_org` (`14.50%`).
3. **Removing all direct & indirect draining features:** `REMOVE_BALANCE_DRAINING` dropped `logistic_regression_balanced` to `val PR-AUC = 0.2827` and `xgboost_weighted` to `val PR-AUC = 0.8354` (frozen test: `PR-AUC = 0.9392`, `F1 = 0.8752`, `FP=144`, `FN=777`).
4. **Nonlinear diagonal approximation on raw columns:** Even with 11 raw core fields (`STRICT_PRE_TRANSACTION`), `logistic_regression_balanced` collapsed to `val PR-AUC = 0.1698`, while depth-6 `xgboost_weighted` (`0.8378`) outperformed depth-4 `xgboost_tuned` (`0.7768`), matching the hypothesis that deeper trees staircase `amount ≈ oldbalanceOrg`.

---

## Visual Results & Explainability Figures

### Exploratory Data Analysis
| Fraud by Transaction Type | Temporal Distribution |
| --- | --- |
| ![Fraud by Type](reports/figures/eda_fraud_by_type.png) | ![Time Step Distribution](reports/figures/eda_time_step_distribution.png) |

### Shortcut Ablation Comparison
![Shortcut Ablation Metrics](reports/figures/shortcut_ablation/shortcut_ablation_metrics.png)

| F1 & Brier Score | Performance Change vs Baseline |
| --- | --- |
| ![F1 and Brier](reports/figures/shortcut_ablation/shortcut_ablation_f1_brier.png) | ![Deltas vs Baseline](reports/figures/shortcut_ablation/shortcut_ablation_deltas.png) |

### SHAP Summary (`REMOVE_BALANCE_DRAINING` — `xgboost_weighted`)
![SHAP Summary Remove Balance Draining](reports/figures/shortcut_ablation/remove_balance_draining/shap_summary.png)

## Dashboard Screenshots

Genuine screenshots captured from the local Streamlit application connected to FastAPI (`ACTIVE_MODEL_PROFILE=remove_balance_draining`, synthetic example transactions only):

### Transaction Analysis & SHAP Explanation
![Transaction Analysis](docs/images/transaction_analysis.png)

### Batch CSV Analysis
![Batch Analysis](docs/images/batch_analysis.png)

### Model Performance
![Model Performance](docs/images/model_performance.png)

### Model Explainability
![Model Explainability](docs/images/model_explainability.png)

---

## Model Limitations

1. **Synthetic data:** PaySim generates only `TRANSFER` and `CASH_OUT` fraud using simplified agent-based balance rules; real payment fraud is far noisier and adversarial.
2. **Post-settlement caveat:** `POST_SETTLEMENT_LOG` includes `newbalanceOrig`/`newbalanceDest`, which are unavailable prior to transaction authorization.
3. **Residual synthetic shortcuts:** Even `REMOVE_BALANCE_DRAINING` and `STRICT_PRE_TRANSACTION` retain synthetic transaction patterns that keep nonlinear tree metrics above realistic live banking expectations.
4. **Delayed labels:** Production fraud precision/recall require delayed verified chargeback/investigation labels (`prediction_logs.verified_label`); input drift alerts reflect covariate shift only.
5. **Ephemeral SQLite hosting:** Local SQLite resets on ephemeral filesystems (e.g., Render free tier). Upgrade `DATABASE_URL` to managed PostgreSQL for durable history (see [docs/deployment.md](docs/deployment.md)).

---

## Installation & Local Execution

No API keys, cloud accounts, or Kaggle credentials are required to run the local demo (the compact verified model bundles are included in `models/artifacts/`).

```bash
git clone <your-repo-url>
cd intelligent-fraud-detection
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

> **macOS note:** XGBoost requires OpenMP runtime (`brew install libomp`).

### Terminal 1 — Start FastAPI Backend
```bash
# Experimental 17-feature shortcut-ablated model (recommended research demo):
ACTIVE_MODEL_PROFILE=remove_balance_draining uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

# Or 21-feature PRE_TRANSACTION baseline:
ACTIVE_MODEL_PROFILE=pre_transaction uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
Swagger docs: `http://127.0.0.1:8000/docs`

*(Invalid `ACTIVE_MODEL_PROFILE` values fail loudly with `status="degraded"` on `/health` and HTTP `503` on prediction endpoints — no silent model switching.)*

### Terminal 2 — Start Streamlit Dashboard
```bash
API_BASE_URL=http://127.0.0.1:8000 streamlit run dashboard/app.py --server.port 8501
```
Dashboard URL: `http://127.0.0.1:8501`

---

## API Documentation

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness, DB check, active `model_profile`, `feature_mode`, `config_error`, and synthetic-dataset warning |
| `GET` | `/model/info` | Active model metadata, feature schema, importances, SHAP summary, and warnings |
| `GET` | `/metrics` | Offline validation & frozen test evaluation metrics from the active artifact |
| `POST` | `/predict` | Score one transaction with probability, risk band, threshold, warnings, and SHAP explanation |
| `POST` | `/predict/batch` | Score a JSON array of transactions |
| `POST` | `/predict/batch/csv` | Validate and score a `.csv` file upload |
| `GET` | `/transactions` | Paginated, filterable prediction history (`risk_category`, `predicted_class`, `tx_type`) |
| `GET` | `/transactions/summary` | Aggregate counts, flagged rate, latency, and risk distribution |
| `GET` | `/monitoring/summary` | Operational latency/error counts, covariate drift check, and delayed-label notice |

#### Example `POST /predict` Request
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "DEMO-001",
    "step": 405,
    "type": "TRANSFER",
    "amount": 50000.0,
    "oldbalanceOrg": 50000.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "nameDest": "C200001"
  }'
```

*(For `pre_transaction` and `remove_balance_draining`, `newbalanceOrig` and `newbalanceDest` are accepted for API schema compatibility but never passed to the model.)*

---

## Testing & Verification

```bash
pytest
```

Covers schema validation, missing-dataset handling, leak-free feature engineering, `PRE_TRANSACTION` exclusion, chronological splitting, SHA-256 artifact integrity, exact `REMOVE_BALANCE_DRAINING` schema compatibility, invalid `ACTIVE_MODEL_PROFILE` refusal, FastAPI endpoints, CSV batch upload, dashboard API client timeout override, SQLAlchemy persistence, and dual-mode / shortcut ablation runners.

## Further Documentation

- [docs/architecture.md](docs/architecture.md) — system design & module boundaries
- [docs/methodology.md](docs/methodology.md) — feature modes, leakage controls, proxy leakage & temporal shift
- [docs/model_card.md](docs/model_card.md) — model profiles, verified metrics, limitations & ethics
- [docs/reproducibility.md](docs/reproducibility.md) — verified dependency versions & full reproduction steps
- [docs/deployment.md](docs/deployment.md) — Render + Streamlit Community Cloud + PostgreSQL upgrade path
