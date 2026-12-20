"""Page 2: Individual transaction scoring and SHAP explanation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dashboard.components.api_client import ApiClientError, FraudApiClient
from dashboard.components.charts import (
    contribution_bar_chart,
    probability_gauge,
    risk_badge_color,
)
from dashboard.components.sidebar import render_status_sidebar

st.set_page_config(page_title="Transaction Analysis | Fraud Intelligence", page_icon="🔎", layout="wide")
client = FraudApiClient()
render_status_sidebar(client)
st.title("🔎 Transaction Analysis")
st.caption("Submit a single transaction to estimate fraud probability and view feature contributions.")

with st.form("single_tx_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        tx_id = st.text_input("Transaction ID (optional)", value="")
        step = st.number_input("Time Step (hours)", min_value=1, max_value=100000, value=120, step=1)
        tx_type = st.selectbox("Transaction Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"])
    with c2:
        amount = st.number_input("Amount", min_value=0.0, value=25000.0, step=500.0, format="%.2f")
        oldbalance_org = st.number_input("Sender Balance Before", min_value=0.0, value=25000.0, step=500.0, format="%.2f")
        newbalance_orig = st.number_input("Sender Balance After", min_value=0.0, value=0.0, step=500.0, format="%.2f")
    with c3:
        oldbalance_dest = st.number_input("Receiver Balance Before", min_value=0.0, value=0.0, step=500.0, format="%.2f")
        newbalance_dest = st.number_input("Receiver Balance After", min_value=0.0, value=0.0, step=500.0, format="%.2f")
        dest_hint = st.selectbox("Destination Account Type", ["Customer (C)", "Merchant (M)"])

    submitted = st.form_submit_button("Analyze Transaction", type="primary", use_container_width=True)

if submitted:
    payload = {
        "step": int(step),
        "type": tx_type,
        "amount": float(amount),
        "oldbalanceOrg": float(oldbalance_org),
        "newbalanceOrig": float(newbalance_orig),
        "oldbalanceDest": float(oldbalance_dest),
        "newbalanceDest": float(newbalance_dest),
        "nameDest": "M000000" if dest_hint.startswith("Merchant") else "C000000",
    }
    if tx_id.strip():
        payload["transaction_id"] = tx_id.strip()

    with st.spinner("Scoring transaction via FastAPI..."):
        try:
            result = client.predict_single(payload)
        except ApiClientError as exc:
            st.error(f"Prediction failed ({exc.status_code or 'network'}): {exc}")
            st.stop()

    st.divider()
    left, right = st.columns([1.1, 1])
    with left:
        st.plotly_chart(
            probability_gauge(result["fraud_probability"], result["applied_threshold"]),
            use_container_width=True,
        )
    with right:
        risk = result["risk_category"]
        color = risk_badge_color(risk)
        st.markdown(
            f"### Risk Classification: <span style='color:{color}; font-weight:700;'>{risk}</span>",
            unsafe_allow_html=True,
        )
        verdict = "FLAGGED FOR MANUAL REVIEW" if result["predicted_class"] == 1 else "NOT FLAGGED"
        st.metric("Predicted Decision", verdict)
        st.metric("Applied Threshold", f"{result['applied_threshold']:.4f}")
        st.caption(
            f"Model: `{result['model_name']}` (`{result['model_version']}`) | "
            f"Profile: `{result.get('model_profile', 'unknown')}` | "
            f"Mode: `{result.get('feature_mode', 'unknown')}` | "
            f"Latency: `{result['inference_latency_ms']:.2f} ms` | "
            f"TX ID: `{result['transaction_id']}`"
        )
        st.warning(result["review_notice"])
        if result.get("model_warning"):
            st.warning(result["model_warning"])
        if result.get("synthetic_dataset_warning"):
            st.info(result["synthetic_dataset_warning"])

    explanation = result.get("explanation")
    if explanation and explanation.get("top_features"):
        st.subheader(f"Prediction Explanation (`{explanation['method']}`)")
        st.plotly_chart(
            contribution_bar_chart(explanation["top_features"]),
            use_container_width=True,
        )
        with st.expander("View Feature Contribution Table"):
            st.dataframe(pd.DataFrame(explanation["top_features"]), use_container_width=True, hide_index=True)
        st.caption(explanation["disclaimer"])
    else:
        st.info("Per-transaction explanation is unavailable for this request.")
