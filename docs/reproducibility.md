# Reproducibility Guide & Verified Environment Snapshot

## No Credentials Required for the Local Demo

Running the API, dashboard, and automated tests locally requires **zero API keys, cloud accounts, or Kaggle credentials**, because the repository includes the compact, SHA-256 verified PaySim model bundles (`models/artifacts/`, ~492 KB total).

Kaggle credentials (`~/.kaggle/kaggle.json`) are only needed if you choose to re-download the raw PaySim CSV via `scripts/download_data.py` instead of downloading it manually.

## Verified Runtime & Dependency Versions

Measured inside Python `3.11.15` on macOS ARM64 (`Darwin 27.0.0`, Apple M2 Pro, 16 GB unified memory):

| Package | Version Used in Verified Experiments | Constraint in `requirements.txt` |
| --- | --- | --- |
| `python` | `3.11.15` | `3.11.x` recommended |
| `numpy` | `2.1.3` | `>=1.26.0,<2.2.0` |
| `pandas` | `2.3.3` | `>=2.2.0,<2.4.0` |
| `scikit-learn` | `1.6.1` | `>=1.4.0,<1.7.0` |
| `xgboost` | `3.0.5` | `>=2.0.0,<3.1.0` |
| `imbalanced-learn` | `0.13.0` | `>=0.12.0,<0.14.0` |
| `shap` | `0.47.2` | `>=0.45.0,<0.48.0` |
| `scipy` | `1.17.1` | `>=1.16.0,<1.18.0` |
| `fastapi` | `0.116.2` | `>=0.111.0,<0.117.0` |
| `pydantic` | `2.11.10` | `>=2.7.0,<2.12.0` |
| `sqlalchemy` | `2.0.59` | `>=2.0.29,<2.1.0` |
| `streamlit` | `1.46.1` | `>=1.35.0,<1.47.0` |
| `plotly` | `6.1.2` | `>=5.20.0,<6.2.0` |
| `pytest` | `8.4.2` | `>=8.2.0,<8.5.0` |
| `httpx` | `0.28.1` | `>=0.27.0,<0.29.0` |

> **macOS note:** XGBoost requires OpenMP runtime (`brew install libomp`).
> **Linux note:** XGBoost uses OpenMP (`libgomp1`), which is included on most standard Linux environments.

## Determinism & Experiment Configuration

- Global random seed: `42` (`Settings.random_state`).
- Shared chronological split (`step_boundary_chronological`, `70% / 15% / 15%`):
  - Train: `step [1, 323]` (`4,463,587` rows, `3,643` fraud)
  - Validation: `step [324, 378]` (`980,416` rows, `564` fraud)
  - Test: `step [379, 743]` (`918,617` rows, `4,006` fraud)
- Feature matrix dtype: `float32` (reduces peak RSS on 16 GB unified memory to `~3.75 GB`).
- SHA-256 verification: Every bundle in `models/artifacts/<profile>/` ships with a `model_metadata.json` sidecar whose `artifact_sha256` digest is checked automatically on startup.
- Multi-threaded XGBoost note: `n_jobs=-1` can introduce tiny floating-point nondeterminism across CPU architectures/thread counts.

## Full Reproduction Steps

1. Download `PS_20174392719_1491204439457_log.csv` (~471 MB) from https://www.kaggle.com/datasets/ealaxi/paysim1 and place it at `data/raw/PS_20174392719_1491204439457_log.csv`.
2. Create a clean Python 3.11 environment and install `requirements.txt`.
3. Run:
   ```bash
   python scripts/run_eda.py
   python scripts/run_ablation.py
   python scripts/run_shortcut_ablation.py
   python scripts/build_remove_balance_draining_bundle.py
   pytest
   ```
