"""Page 5: Offline model evaluation metrics, curves, and experiment comparison."""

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
    confusion_matrix_heatmap,
    threshold_sensitivity_chart,
)
from dashboard.components.sidebar import render_status_sidebar

st.set_page_config(page_title="Model Performance | Fraud Intelligence", page_icon="📈", layout="wide")
client = FraudApiClient()
render_status_sidebar(client)
st.title("📈 Model Performance")
st.caption("Actual offline validation and frozen test metrics stored in the active model artifact.")
try:
    payload = client.metrics()
except ApiClientError as exc:
    st.warning(f"Model evaluation metrics unavailable: {exc}")
    st.info("Run `python scripts/train_model.py` after placing the PaySim dataset in `data/raw/`.")
    st.stop()

if not payload.get("is_real_paysim", False):
    st.warning(
        "Active model artifact was NOT trained on the real PaySim dataset. "
        "Metrics below reflect a non-PaySim run."
    )

eval_m = payload["evaluation_metrics"]
test_m = eval_m["test_metrics"]

st.markdown(
    f"**Champion Model:** `{payload['model_name']}` | "
    f"**Profile:** `{payload.get('model_profile', 'unknown')}` | "
    f"**Feature Mode:** `{payload.get('feature_mode', 'unknown')}` | "
    f"**Version:** `{payload['model_version']}` | "
    f"**Frozen Threshold:** `{payload['threshold']:.4f}`"
)
if payload.get("model_warning"):
    st.warning(payload["model_warning"])
if payload.get("synthetic_dataset_warning"):
    st.info(payload["synthetic_dataset_warning"])

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Test PR-AUC", f"{test_m['pr_auc']:.4f}")
c2.metric("Test ROC-AUC", f"{test_m['roc_auc']:.4f}")
c3.metric("Test Precision", f"{test_m['precision']:.4f}")
c4.metric("Test Recall", f"{test_m['recall']:.4f}")
c5.metric("Test F1", f"{test_m['f1']:.4f}")

left, right = st.columns(2)
with left:
    st.plotly_chart(confusion_matrix_heatmap(test_m["confusion_matrix"]), use_container_width=True)
with right:
    sweep = eval_m.get("threshold_sweep", [])
    if sweep:
        st.plotly_chart(
            threshold_sensitivity_chart(sweep, payload["threshold"]),
            use_container_width=True,
        )
    else:
        st.info(
            "Threshold sweep curve was not embedded in this model artifact. "
            f"Frozen validation threshold: `{payload['threshold']:.4f}`."
        )

st.subheader("Saved Evaluation Curves")
fig_root = Path(__file__).resolve().parents[2] / "reports" / "figures"
mode_name = str(payload.get("feature_mode", ""))
profile_name = str(payload.get("model_profile", ""))


def _find_figure(filename: str) -> Path | None:
    candidates = [
        fig_root / mode_name / filename,
        fig_root / "shortcut_ablation" / mode_name / filename,
        fig_root / profile_name / filename,
        fig_root / "shortcut_ablation" / profile_name / filename,
        fig_root / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


pr_path = _find_figure("model_pr_curves.png")
roc_path = _find_figure("model_roc_curves.png")
if pr_path or roc_path:
    fc1, fc2 = st.columns(2)
    if pr_path:
        fc1.image(str(pr_path), caption="Precision-Recall Curves (Validation)")
    if roc_path:
        fc2.image(str(roc_path), caption="ROC Curves (Validation)")
else:
    st.caption(
        f"No standalone PR/ROC curve PNGs were stored for profile `{profile_name}` "
        "(metrics above come directly from the verified model artifact)."
    )

st.subheader("Model Comparison Table (Validation Set)")
comp = eval_m.get("experiment_comparison", [])
if comp:
    st.dataframe(pd.DataFrame(comp), use_container_width=True, hide_index=True)

st.subheader("Operating Points (Test Set)")
op = eval_m.get("test_operating_points", {})
if op:
    o1, o2 = st.columns(2)
    o1.write("**Recall at Precision Levels**")
    o1.json(op.get("recall_at_precision", {}))
    o2.write("**Precision at Recall Levels**")
    o2.json(op.get("precision_at_recall", {}))
