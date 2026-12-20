"""Page 4: Filterable, paginated transaction prediction history."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dashboard.components.api_client import ApiClientError, FraudApiClient
from dashboard.components.sidebar import render_status_sidebar

st.set_page_config(page_title="Transaction History | Fraud Intelligence", page_icon="🗂️", layout="wide")
client = FraudApiClient()
render_status_sidebar(client)
st.title("🗂️ Transaction History")
st.caption("Persisted prediction logs stored via SQLAlchemy (SQLite locally; PostgreSQL-ready).")

f1, f2, f3, f4 = st.columns(4)
with f1:
    risk_filter = st.selectbox("Risk Category", ["ALL", "HIGH", "MEDIUM", "LOW"])
with f2:
    class_filter = st.selectbox("Predicted Class", ["ALL", "Flagged (1)", "Not Flagged (0)"])
with f3:
    type_filter = st.selectbox("Transaction Type", ["ALL", "TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"])
with f4:
    page_size = st.selectbox("Rows per Page", [10, 25, 50, 100], index=1)

page = st.number_input("Page", min_value=1, value=1, step=1)

risk_param = None if risk_filter == "ALL" else risk_filter
class_param = None if class_filter == "ALL" else (1 if class_filter.startswith("Flagged") else 0)
type_param = None if type_filter == "ALL" else type_filter

try:
    data = client.transactions(
        page=int(page),
        page_size=int(page_size),
        risk_category=risk_param,
        predicted_class=class_param,
        tx_type=type_param,
    )
except ApiClientError as exc:
    st.error(f"Could not fetch transaction history: {exc}")
    st.stop()

st.write(
    f"Showing page **{data['page']}** of **{data['total_pages']}** "
    f"({data['total']:,} matching records)"
)

items = data.get("items", [])
if items:
    df = pd.DataFrame(items)
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("No matching prediction records found.")
