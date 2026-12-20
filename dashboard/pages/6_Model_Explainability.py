"""Page 6: Global feature importance & SHAP summary."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dashboard.components.api_client import ApiClientError, FraudApiClient
from dashboard.components.charts import global_importance_chart
from dashboard.components.sidebar import render_status_sidebar

st.set_page_config(page_title="Model Explainability | Fraud Intelligence", page_icon="🧠", layout="wide")
client = FraudApiClient()
render_status_sidebar(client)
st.title("🧠 Model Explainability")
st.caption("Statistical explanations of model behavior — NOT causal claims about why fraud occurs.")
try:
    info = client.model_info()
except ApiClientError as exc:
    st.warning(f"Explainability data unavailable: {exc}")
    st.stop()

st.info(
    "Important: Feature importances and SHAP values describe how inputs influenced "
    "the model's predictions relative to its baseline. They do not imply causation."
)

col1, col2 = st.columns(2)
with col1:
    global_imp = info.get("global_feature_importance", [])
    if global_imp:
        st.plotly_chart(
            global_importance_chart(global_imp, "importance", "Global Feature Importance"),
            use_container_width=True,
        )
    else:
        st.caption("Global feature importance not available.")

with col2:
    shap_sum = info.get("shap_summary", [])
    if shap_sum:
        st.plotly_chart(
            global_importance_chart(shap_sum, "mean_abs_shap", "SHAP Mean |Contribution|"),
            use_container_width=True,
        )
    else:
        st.caption("SHAP summary table not available.")

fig_root = Path(__file__).resolve().parents[2] / "reports" / "figures"
mode_name = str(info.get("feature_mode", ""))
profile_name = str(info.get("model_profile", ""))
shap_fig = None
for candidate in (
    fig_root / mode_name / "shap_summary.png",
    fig_root / "shortcut_ablation" / mode_name / "shap_summary.png",
    fig_root / profile_name / "shap_summary.png",
    fig_root / "shortcut_ablation" / profile_name / "shap_summary.png",
    fig_root / "shap_summary.png",
):
    if candidate.is_file():
        shap_fig = candidate
        break

if shap_fig is not None:
    st.subheader("SHAP Summary Beeswarm Plot")
    st.image(str(shap_fig), use_container_width=True)
else:
    st.caption(f"No saved SHAP beeswarm image found for profile `{profile_name}`.")

with st.expander("Inspect Feature Set & Training Metadata"):
    st.write("**Transformed Feature Names:**", info.get("feature_names", []))
    st.json(info.get("training_metadata", {}))
