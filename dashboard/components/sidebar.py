"""Reusable sidebar status panel displayed across all dashboard pages."""

from __future__ import annotations

import streamlit as st

from dashboard.components.api_client import ApiClientError, FraudApiClient


def render_status_sidebar(client: FraudApiClient | None = None) -> None:
    """Render live FastAPI connectivity, active model profile, and advisory notice."""
    api = client or FraudApiClient()
    with st.sidebar:
        st.title("🛡️ Fraud Intelligence")
        st.caption("Advisory review console — backed by FastAPI + versioned ML pipeline.")
        st.divider()
        try:
            health = api.health()
            if health["status"] == "ok":
                st.success("API Status: Healthy")
            else:
                st.warning("API Status: Degraded")
            st.caption(f"Model Loaded: `{health['model_loaded']}`")
            if health.get("model_profile"):
                st.caption(f"Profile: `{health['model_profile']}`")
            if health.get("feature_mode"):
                st.caption(f"Feature Mode: `{health['feature_mode']}`")
            if health.get("model_version"):
                st.caption(f"Version: `{health['model_version']}`")
            if health.get("config_error"):
                st.error(f"Config Error: {health['config_error']}")
            st.caption(f"Database OK: `{health['database_ok']}`")
        except ApiClientError as exc:
            st.error("API Offline")
            st.caption(str(exc))

        st.divider()
        st.caption(
            "Important: Predictions are advisory risk scores for manual review, "
            "not automatic financial blocking."
        )
