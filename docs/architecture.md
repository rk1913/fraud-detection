# System Architecture

## Overview

The Intelligent Fraud Detection System separates offline ML experimentation, versioned model artifact storage, real-time/batch inference API serving, persistence, monitoring, and the analyst dashboard into clean modular layers.

```mermaid
flowchart LR
    A["PaySim CSV\n(data/raw/)"] --> B["Data Validation & EDA\n(src/data/, src/evaluation/)"]
    B --> C["Chronological Split\n(train 70% / val 15% / test 15%)"]
    C --> D["Feature Engineering &\nPreprocessing Pipeline\n(src/features/)"]
    D --> E["Controlled Experiments &\nThreshold Tuning\n(src/training/)"]
    E --> F["Frozen Model Bundle\n(models/artifacts/*.joblib + .json)"]

    U["Analyst / Client"] --> S["Streamlit Dashboard\n(dashboard/)"]
    S -->|"HTTP JSON / CSV"| API["FastAPI Backend\n(api/)"]
    F -->|"SHA-256 verified load at startup"| API
    API -->|"SQLAlchemy 2.0"| DB[("SQLite (local)\nPostgreSQL (prod upgrade)")]
    API --> M["Operational Monitor &\nInput Drift Check"]
```

## Module Boundaries

- `src/config.py`: Centralized typed settings (`pydantic-settings`), schema constants, and path resolution (no hardcoded absolute paths).
- `src/data/`: Memory-conscious CSV loader (`load_data.py`), schema/data-quality validator and leakage checker (`validate_data.py`).
- `src/features/`: Leak-free sklearn-compatible feature transformer (`feature_engineering.py`) and chronological splitter + column transformer builder (`preprocessing.py`).
- `src/evaluation/`: Imbalance-aware metrics, threshold optimization, operating points, calibration (`metrics.py`), matplotlib/seaborn figure generators (`plots.py`), and SHAP/fallback explainer (`explainability.py`).
- `src/training/`: Bundle persistence with SHA-256 integrity verification (`artifact.py`), validation-only XGBoost tuning (`tune.py`), full training orchestration (`train.py`), and standalone re-evaluation (`evaluate.py`).
- `api/`: FastAPI app factory (`main.py`), Pydantic v2 schemas (`schemas.py`), SQLAlchemy ORM & session factory (`database.py`), inference wrapper (`predictor.py`), monitoring & drift detection (`monitoring.py`), and route modules (`routes/`).
- `dashboard/`: Multi-page Streamlit UI (`app.py`, `pages/1_Overview.py`..`6_Model_Explainability.py`) communicating strictly over HTTP via `components/api_client.py`.
- `tests/`: Automated pytest suite covering data validation, feature engineering, model artifacts, database persistence, and FastAPI endpoints.

## Design Rationale

- **No ML logic in Streamlit**: Prevents train/serve skew and keeps frontend lightweight for Streamlit Community Cloud.
- **No model training at API startup**: API loads a pre-trained, checksum-verified bundle; returns HTTP `503` if missing rather than fabricating scores.
- **No raw PII/account IDs persisted in prediction logs**: `nameOrig`/`nameDest` are excluded from database storage and never encoded numerically.
- **Database abstraction**: SQLAlchemy 2.0 enables switching from local SQLite to managed PostgreSQL purely by updating `DATABASE_URL`.
