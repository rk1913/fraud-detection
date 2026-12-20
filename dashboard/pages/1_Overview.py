"""Page 1: Operational overview & live risk telemetry."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dashboard.components.api_client import ApiClientError, FraudApiClient
from dashboard.components.charts import probability_histogram, risk_distribution_bar
from dashboard.components.sidebar import render_status_sidebar

st.set_page_config(page_title="Overview | Fraud Intelligence", page_icon="📊", layout="wide")
client = FraudApiClient()
render_status_sidebar(client)
st.title("📊 Overview")
st.caption("Live summary of transactions scored by the FastAPI service.")

try:
    summary = client.transactions_summary()
    monitoring = client.monitoring_summary()
    recent = client.transactions(page=1, page_size=200)
except ApiClientError as exc:
    st.error(f"Unable to load overview data: {exc}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Analyzed", f"{summary['total_predictions']:,}")
col2.metric(
    "Flagged for Review",
    f"{summary['flagged_transactions']:,}",
    delta=f"{summary['flagged_rate'] * 100:.2f}% rate",
)
col3.metric("Avg Fraud Probability", f"{summary['avg_fraud_probability'] * 100:.2f}%")
col4.metric("Avg Latency", f"{summary['avg_latency_ms']:.2f} ms")

left, right = st.columns(2)
with left:
    st.plotly_chart(risk_distribution_bar(summary["risk_distribution"]), use_container_width=True)
with right:
    items = recent.get("items", [])
    if items:
        st.plotly_chart(probability_histogram(items), use_container_width=True)
    else:
        st.info("No transactions scored yet. Use Transaction Analysis or Batch Analysis to score records.")

st.subheader("Recent Transaction Activity")
if recent.get("items"):
    df = pd.DataFrame(recent["items"][:20])[
        [
            "transaction_id",
            "tx_type",
            "amount",
            "fraud_probability",
            "risk_category",
            "predicted_class",
            "model_version",
            "source",
            "created_at",
        ]
    ]
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.caption("Prediction history is currently empty.")

st.divider()
st.subheader("Operational Monitoring & Input Drift")
svc = monitoring["service"]
drift = monitoring["input_drift"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Uptime", f"{svc['uptime_seconds']:.0f} s")
m2.metric("Prediction Requests", f"{svc['prediction_requests']:,}")
m3.metric("Latency p95", f"{svc['latency_ms']['p95']:.2f} ms")
m4.metric("Validation / API Errors", f"{svc['validation_failures']} / {svc['api_errors']}")

st.write(f"**Input Drift Status:** `{drift['status']}`")
st.caption(drift.get("note", ""))
if drift.get("features"):
    drift_df = pd.DataFrame.from_dict(drift["features"], orient="index").reset_index(names="feature")
    st.dataframe(drift_df, use_container_width=True, hide_index=True)
st.caption(monitoring["ground_truth_monitoring"]["note"])
