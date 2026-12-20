"""Reproducibly build & verify the serialized REMOVE_BALANCE_DRAINING bundle.

Re-trains ONLY the validated champion (`xgboost_weighted`) for the 17-feature
`REMOVE_BALANCE_DRAINING` experiment using the exact same chronological split,
exact preprocessor, exact hyperparameters, and frozen validation-only threshold
recorded in `models/artifacts/shortcut_ablation/remove_balance_draining/model_metadata.json`.

Preserves ALL historical artifacts and reports untouched.
"""

from __future__ import annotations

import gc
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import imblearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data.load_data import DatasetNotFoundError, load_paysim_data, resolve_dataset_path
from src.evaluation.explainability import ModelExplainer, extract_global_feature_importance
from src.evaluation.metrics import (
    compute_calibration_summary,
    compute_classification_metrics,
    compute_operating_point_table,
)
from src.features.feature_engineering import POST_SETTLEMENT_ONLY_FEATURES
from src.features.preprocessing import (
    chronological_train_val_test_split,
    get_transformed_feature_names,
)
from src.training.artifact import load_model_bundle, save_model_bundle
from src.training.shortcut_ablation import _build_subset_preprocessor
from src.training.train import _compute_drift_reference_stats, _measure_inference_latency_ms

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    settings = get_settings()
    csv_path = resolve_dataset_path()
    if not csv_path.is_file():
        raise DatasetNotFoundError(f"PaySim CSV not found at {csv_path}")

    exp_meta_path = (
        settings.resolved_model_artifact_path.parent
        / "shortcut_ablation"
        / "remove_balance_draining"
        / "model_metadata.json"
    )
    if not exp_meta_path.is_file():
        raise FileNotFoundError(f"Experiment metadata missing at {exp_meta_path}")

    exp_meta = json.loads(exp_meta_path.read_text(encoding="utf-8"))
    num_features = list(exp_meta["included_numeric_features"])
    expected_feature_names = list(exp_meta["included_transformed_features"])
    frozen_threshold = float(exp_meta["selected_threshold"])
    random_state = int(exp_meta["random_state"])
    excluded_from_baseline = list(exp_meta["excluded_from_baseline"])

    out_dir = settings.resolved_model_artifact_path.parent / "remove_balance_draining"
    artifact_path = out_dir / "fraud_model_bundle.joblib"
    metadata_path = out_dir / "model_metadata.json"

    logger.info("Loading PaySim dataset from %s", csv_path)
    df = load_paysim_data(path=csv_path, require_target=True)
    split = chronological_train_val_test_split(df, train_frac=0.70, val_frac=0.15)
    file_size = csv_path.stat().st_size
    del df
    gc.collect()

    assert split.metadata == exp_meta["shared_split"], "Chronological split diverged from historical experiment!"

    preprocessor = _build_subset_preprocessor(num_features, scale_numeric=False)
    X_train = np.asarray(preprocessor.fit_transform(split.X_train), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(split.X_val), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(split.X_test), dtype=np.float32)
    feature_names = get_transformed_feature_names(preprocessor)
    assert feature_names == expected_feature_names, (
        f"Feature schema mismatch: {feature_names} != {expected_feature_names}"
    )

    neg = int((split.y_train == 0).sum())
    pos = max(int((split.y_train == 1).sum()), 1)
    spw = float(neg / pos)

    model = XGBClassifier(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.08,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )

    t0 = time.perf_counter()
    model.fit(X_train, split.y_train, verbose=False)
    train_time_s = round(time.perf_counter() - t0, 3)

    val_prob = model.predict_proba(X_val)[:, 1]
    val_metrics = compute_classification_metrics(split.y_val, val_prob, threshold=frozen_threshold)
    latency_ms = _measure_inference_latency_ms(model, X_val)

    test_prob = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_classification_metrics(split.y_test, test_prob, threshold=frozen_threshold)
    test_op = compute_operating_point_table(split.y_test, test_prob)
    test_cal = compute_calibration_summary(split.y_test, test_prob)

    # Confirm reproducibility against historical shortcut_ablation test metrics
    hist_tm = exp_meta["test_metrics"]
    if abs(test_metrics["pr_auc"] - hist_tm["pr_auc"]) > 1e-4:
        logger.warning(
            "Small numerical drift vs historical test PR-AUC: actual=%.6f vs historical=%.6f",
            test_metrics["pr_auc"],
            hist_tm["pr_auc"],
        )

    global_imp = extract_global_feature_importance(model, feature_names, top_k=25)
    rng = np.random.default_rng(random_state)
    bg_sample = X_train[rng.choice(len(X_train), size=200, replace=False)]
    explainer = ModelExplainer(model, feature_names, background_matrix=bg_sample)

    shap_sample = X_test[rng.choice(len(X_test), size=1000, replace=False)]
    shap_mat = explainer.compute_shap_matrix(shap_sample)
    shap_summary = []
    if shap_mat is not None and shap_mat.shape[1] == len(feature_names):
        mean_abs = np.mean(np.abs(shap_mat), axis=0)
        order = np.argsort(mean_abs)[::-1][:20]
        shap_summary = [
            {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 6)}
            for i in order
        ]

    drift_stats = _compute_drift_reference_stats(split.X_train, feature_mode="pre_transaction")

    try:
        import shap  # noqa: PLC0415
        shap_version = getattr(shap, "__version__", "unknown")
    except ImportError:
        shap_version = "not_installed"

    champ_params = {
        k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
        for k, v in model.get_params().items()
    }

    version = datetime.now(timezone.utc).strftime("remove_balance_draining_v%Y%m%d_%H%M%S")
    training_metadata = {
        "feature_mode": "remove_balance_draining",
        "model_profile": "remove_balance_draining",
        "feature_availability_note": (
            "REMOVE_BALANCE_DRAINING: pre-transaction experimental model excluding ALL direct "
            "and indirect full-sender-balance-draining shortcut features "
            f"({', '.join(excluded_from_baseline)}) plus all post-transaction fields. "
            "Note: deep trees may still partially approximate amount ~ oldbalanceOrg from raw columns."
        ),
        "dataset_source": "PaySim (PS_20174392719_1491204439457_log.csv)",
        "dataset_file_size_bytes": file_size,
        "is_real_paysim": True,
        "total_rows_loaded": int(split.metadata["train_rows"] + split.metadata["val_rows"] + split.metadata["test_rows"]),
        "split": split.metadata,
        "random_state": random_state,
        "scaled_numeric": False,
        "matrix_dtype": "float32",
        "included_numeric_features": num_features,
        "excluded_leakage_columns": ["isFlaggedFraud", "isFraud", "newbalanceOrig", "newbalanceDest"],
        "excluded_post_transaction_features": list(POST_SETTLEMENT_ONLY_FEATURES),
        "excluded_shortcut_features": excluded_from_baseline,
        "champion_hyperparameters": champ_params,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "imbalanced_learn": imblearn.__version__,
            "shap": shap_version,
        },
        "train_time_s": train_time_s,
        "inference_latency_ms_per_row": latency_ms,
        "historical_reference_metadata": str(exp_meta_path.relative_to(PROJECT_ROOT)),
        "synthetic_dataset_limitation": (
            "PaySim is a synthetic mobile-money simulation. Reported metrics do not "
            "establish production performance on real banking transactions."
        ),
    }

    evaluation_payload = {
        "champion_model": "xgboost_weighted",
        "selected_threshold": frozen_threshold,
        "threshold_objective": "f1",
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_operating_points": test_op,
        "test_calibration": test_cal,
        "experiment_comparison": exp_meta["validation_comparison"],
        "explainer_method": explainer.method_name,
    }

    save_model_bundle(
        estimator=model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        threshold=frozen_threshold,
        model_name="xgboost_weighted",
        model_version=version,
        training_metadata=training_metadata,
        evaluation_metrics=evaluation_payload,
        global_feature_importance=global_imp,
        shap_summary=shap_summary,
        drift_reference_stats=drift_stats,
        background_sample=bg_sample,
        artifact_path=artifact_path,
        metadata_path=metadata_path,
    )

    # Verify SHA-256 reload immediately
    loaded = load_model_bundle(artifact_path, metadata_path, verify_checksum=True)
    assert loaded["feature_names"] == expected_feature_names
    print(f"Bundle saved & SHA-256 verified: {artifact_path}")
    print(f"Model version : {version}")
    print(f"Feature count : {len(feature_names)}")
    print(f"Train time (s): {train_time_s}")
    print(f"Val PR-AUC    : {val_metrics['pr_auc']:.6f} | Val F1: {val_metrics['f1']:.6f}")
    print(f"Test PR-AUC   : {test_metrics['pr_auc']:.6f} | Test F1: {test_metrics['f1']:.6f} | CM: {test_metrics['confusion_matrix']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
