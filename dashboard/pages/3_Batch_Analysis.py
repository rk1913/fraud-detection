"""Page 3: Batch CSV upload, validation, scoring, and export."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dashboard.components.api_client import ApiClientError, FraudApiClient
from dashboard.components.sidebar import render_status_sidebar

st.set_page_config(page_title="Batch Analysis | Fraud Intelligence", page_icon="📁", layout="wide")
render_status_sidebar()
st.title("📁 Batch CSV Analysis")
st.caption("Upload a CSV file containing transactions to validate and score via FastAPI.")

REQUIRED_COLS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

st.markdown(f"**Required columns:** `{', '.join(REQUIRED_COLS)}`")
st.markdown("**Optional columns:** `transaction_id`, `nameOrig`, `nameDest`")

uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])

if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    try:
        preview_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        st.stop()

    missing = [c for c in REQUIRED_COLS if c not in preview_df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    st.write(f"Loaded preview: **{len(preview_df):,} rows × {preview_df.shape[1]} columns**")
    st.dataframe(preview_df.head(10), use_container_width=True, hide_index=True)

    if st.button("Score Batch via FastAPI", type="primary"):
        client = FraudApiClient()
        with st.spinner(f"Scoring {len(preview_df):,} rows..."):
            try:
                response = client.predict_batch_csv(uploaded.name, raw_bytes)
            except ApiClientError as exc:
                st.error(f"Batch scoring failed: {exc}")
                st.stop()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows Scored", f"{response['count']:,}")
        c2.metric("Flagged", f"{response['flagged_count']:,}")
        c3.metric("Threshold", f"{response['applied_threshold']:.4f}")
        c4.metric("Total Latency", f"{response['total_latency_ms']:.2f} ms")

        pred_df = pd.DataFrame(response["predictions"])
        dup_cols = [c for c in pred_df.columns if c in preview_df.columns or c == "row_index"]
        merged = pd.concat(
            [preview_df.reset_index(drop=True), pred_df.drop(columns=dup_cols)],
            axis=1,
        )
        st.dataframe(merged.head(100), use_container_width=True, hide_index=True)

        csv_out = merged.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scored Results CSV",
            data=csv_out,
            file_name=f"scored_{uploaded.name}",
            mime="text/csv",
            use_container_width=True,
        )
