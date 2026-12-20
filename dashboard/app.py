"""Streamlit entry point for the Intelligent Fraud Detection System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dashboard.components.api_client import FraudApiClient
from dashboard.components.sidebar import render_status_sidebar

st.set_page_config(
    page_title="Intelligent Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

client = FraudApiClient()
render_status_sidebar(client)

st.title("Intelligent Fraud Detection System")
st.markdown(
    """
    Welcome to the **Intelligent Fraud Detection & Risk Analytics Console**.

    Use the sidebar navigation to explore:
    1. **Overview** — Real-time scored volume, risk distribution, latency, and input drift monitor.
    2. **Transaction Analysis** — Score a single transaction with probability gauge and SHAP explanations.
    3. **Batch Analysis** — Upload a CSV file, validate schema, score rows, and download results.
    4. **Transaction History** — Filter and paginate persisted SQLAlchemy prediction logs.
    5. **Model Performance** — Inspect validation/test PR-AUC, ROC-AUC, confusion matrix, and model comparison.
    6. **Model Explainability** — Explore global feature importance and SHAP contribution patterns.
    """
)
st.info(
    "All metrics and predictions are fetched live from the FastAPI backend. "
    "No hardcoded or fabricated statistics are displayed."
)
