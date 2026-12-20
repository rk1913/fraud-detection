# Deployment Guide (Low-Cost Production Workflow)

Target hosting stack:
- **Source Control:** GitHub
- **Backend API:** Render Web Service (native Python runtime, Free tier compatible)
- **Frontend Dashboard:** Streamlit Community Cloud (Free)
- **Database:** SQLite locally (with explicit ephemeral-storage warning) → Managed PostgreSQL for durable production history

> No external accounts or paid resources are created automatically. Follow these steps only when ready to deploy.

## 1. Prerequisites

1. Confirm the verified model bundles exist under `models/artifacts/pre_transaction/`, `models/artifacts/remove_balance_draining/`, and `models/artifacts/post_settlement_log/` (each containing `fraud_model_bundle.joblib` and `model_metadata.json`).
2. Push repository to GitHub (largest artifact is `273 KB`, well under GitHub's 100 MB limit). Never commit raw PaySim CSVs, `.env`, or `.db` files (already excluded in `.gitignore`).

## 2. Deploy FastAPI Backend on Render

1. Create a new **Web Service** on Render connected to your GitHub repo (or use `render.yaml` Blueprint).
2. Runtime: **Python** (version `3.11.x`; set `PYTHON_VERSION=3.11.15` or matching Render-supported `3.11.x` release).
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
5. Health Check Path: `/health`
6. Environment variables:
   - `APP_ENV=production`
   - `LOG_LEVEL=INFO`
   - `ACTIVE_MODEL_PROFILE=remove_balance_draining` *(or `pre_transaction`; invalid values fail loudly with HTTP `503`)*
   - `CORS_ORIGINS=https://<your-app>.streamlit.app`
   - `DATABASE_URL=sqlite:///./data/fraud_detection.db` (demo only)
   - `ENABLE_SHAP_ON_SINGLE_PREDICT=true`
   - `RATE_LIMIT_REQUESTS_PER_MIN=120`
7. Verify once deployed:
   - `https://<your-render-service>.onrender.com/health`
   - `https://<your-render-service>.onrender.com/docs`

### Important SQLite Persistence Limitation

Render's free tier uses an **ephemeral filesystem**. Any rows written to a local SQLite file are wiped on restarts, redeploys, or spin-down cycles.

**PostgreSQL Upgrade Path (Zero Code Changes):**
1. Provision a free/low-cost managed PostgreSQL database (e.g., Render Postgres, Neon, or Supabase).
2. Install PostgreSQL driver in `requirements.txt` (`psycopg[binary]>=3.2.0`).
3. Set `DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME` in Render environment variables.
4. Redeploy — SQLAlchemy `init_db()` creates tables and indexes automatically.

## 3. Deploy Streamlit Dashboard on Streamlit Community Cloud

1. Go to Streamlit Community Cloud → **New app**.
2. Select your GitHub repository and branch.
3. Main file path: `dashboard/app.py`
4. In **App Settings → Secrets / Environment Variables**, set:
   ```toml
   API_BASE_URL = "https://<your-render-service>.onrender.com"
   ```
5. Update `CORS_ORIGINS` on Render to match your exact Streamlit URL.
6. Confirm sidebar displays `API Status: Healthy` and `Model Loaded: True`.

## 4. Security Checklist

- Keep `.env` out of Git.
- Do not load untrusted `.joblib` files; startup verifies SHA-256 against `model_metadata.json`.
- Restrict `CORS_ORIGINS` to your deployed dashboard origin(s).
- Enforce `MAX_UPLOAD_MB` and `MAX_BATCH_SIZE` for CSV uploads.
- Keep stack traces disabled in public error responses (handled in `api/main.py`).
