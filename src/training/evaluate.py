"""Standalone evaluation of a saved model artifact bundle on a PaySim CSV."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from src.config import get_settings
from src.data.load_data import load_paysim_data
from src.evaluation.metrics import (
    compute_calibration_summary,
    compute_classification_metrics,
    compute_operating_point_table,
)
from src.evaluation.plots import plot_confusion_matrix
from src.features.preprocessing import chronological_train_val_test_split
from src.training.artifact import load_model_bundle

logger = logging.getLogger(__name__)


def evaluate_saved_model(
    dataset_path: Optional[Path] = None,
    artifact_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    nrows: Optional[int] = None,
    output_json: Optional[Path] = None,
) -> dict[str, Any]:
    settings = get_settings()
    art_path = artifact_path or settings.resolved_model_artifact_path
    meta_path = metadata_path or settings.resolved_model_metadata_path

    bundle = load_model_bundle(art_path, meta_path)
    df = load_paysim_data(path=dataset_path, nrows=nrows, require_target=True)
    split = chronological_train_val_test_split(df, train_frac=0.70, val_frac=0.15)

    X_test_mat = bundle["preprocessor"].transform(split.X_test)
    probs = bundle["estimator"].predict_proba(X_test_mat)[:, 1]
    threshold = float(bundle["threshold"])

    metrics = compute_classification_metrics(split.y_test, probs, threshold=threshold)
    result = {
        "model_version": bundle["model_version"],
        "model_name": bundle["model_name"],
        "threshold": threshold,
        "test_rows": int(len(split.y_test)),
        "metrics": metrics,
        "operating_points": compute_operating_point_table(split.y_test, probs),
        "calibration": compute_calibration_summary(split.y_test, probs),
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            output_json.parent / "re_evaluation_confusion_matrix.png",
            title=f"Re-Evaluation Confusion Matrix — {bundle['model_name']}",
        )

    return result
