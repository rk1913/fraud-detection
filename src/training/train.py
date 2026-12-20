"""End-to-end training, controlled experiment comparison, and artifact freezing."""

from __future__ import annotations

import gc
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import imblearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import get_settings
from src.data.load_data import load_paysim_data
from src.data.validate_data import validate_paysim_dataframe
from src.evaluation.explainability import (
    ModelExplainer,
    extract_global_feature_importance,
)
from src.evaluation.metrics import (
    compute_calibration_summary,
    compute_classification_metrics,
    compute_operating_point_table,
    optimize_threshold,
)
from src.evaluation.plots import (
    generate_eda_figures,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr_and_roc_curves,
    plot_shap_summary,
    plot_threshold_sensitivity,
)
from src.features.feature_engineering import (
    POST_SETTLEMENT_ONLY_FEATURES,
    FeatureMode,
    validate_feature_mode,
)
from src.features.preprocessing import (
    ChronologicalSplit,
    build_feature_preprocessor,
    chronological_train_val_test_split,
    get_transformed_feature_names,
)
from src.training.artifact import save_model_bundle
from src.training.tune import tune_xgboost_on_validation

logger = logging.getLogger(__name__)


def _compute_drift_reference_stats(
    X_train_df: pd.DataFrame,
    feature_mode: FeatureMode = "post_settlement_log",
) -> dict[str, dict[str, float]]:
    """Store training numeric feature quantiles/mean/std for input drift monitoring."""
    cols = (
        ("amount", "oldbalanceOrg", "oldbalanceDest")
        if feature_mode == "pre_transaction"
        else ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")
    )
    stats: dict[str, dict[str, float]] = {}
    for col in cols:
        if col not in X_train_df.columns:
            continue
        vals = pd.to_numeric(X_train_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        stats[col] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "p10": round(float(np.quantile(vals, 0.10)), 4),
            "p50": round(float(np.quantile(vals, 0.50)), 4),
            "p90": round(float(np.quantile(vals, 0.90)), 4),
            "p99": round(float(np.quantile(vals, 0.99)), 4),
        }
    return stats


def _resample_training_only(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply resampling strictly to the training matrix (never val/test)."""
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    if strategy == "none" or pos_count < 2 or neg_count < 2:
        return X_train, y_train

    if strategy == "undersample":
        # Aim for a 1:20 ratio (or 1:1 if dataset is tiny) to keep major class coverage
        target_neg = min(neg_count, max(pos_count * 20, pos_count))
        sampling_ratio = pos_count / target_neg
        sampler = RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=random_state)
        return sampler.fit_resample(X_train, y_train)

    if strategy == "oversample":
        # Conservative 1:10 oversampling avoids excessive duplicate overfitting
        target_pos = min(neg_count, max(pos_count * 10, pos_count))
        sampling_ratio = target_pos / neg_count
        if sampling_ratio <= pos_count / neg_count:
            return X_train, y_train
        sampler = RandomOverSampler(sampling_strategy=sampling_ratio, random_state=random_state)
        return sampler.fit_resample(X_train, y_train)

    if strategy == "smote":
        k_neighbors = min(5, pos_count - 1)
        target_pos = min(neg_count, max(pos_count * 5, pos_count + 1))
        sampling_ratio = target_pos / neg_count
        if k_neighbors < 1 or sampling_ratio <= pos_count / neg_count:
            return X_train, y_train
        sampler = SMOTE(
            sampling_strategy=sampling_ratio,
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
        return sampler.fit_resample(X_train, y_train)

    raise ValueError(f"Unknown resampling strategy: {strategy}")


def _measure_inference_latency_ms(model: Any, X_sample: np.ndarray) -> float:
    """Estimate mean per-row inference latency (ms) over a batch."""
    n = min(len(X_sample), 2000)
    if n == 0:
        return 0.0
    batch = X_sample[:n]
    t0 = time.perf_counter()
    _ = model.predict_proba(batch)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(float(elapsed_ms / n), 6)


def _build_experiment_configs(
    y_train: np.ndarray,
    random_state: int,
    quick: bool,
) -> list[dict[str, Any]]:
    neg = int((y_train == 0).sum())
    pos = max(int((y_train == 1).sum()), 1)
    spw = float(neg / pos)

    n_trees = 80 if quick else 150
    configs: list[dict[str, Any]] = [
        {
            "name": "logistic_regression_balanced",
            "family": "LogisticRegression",
            "resampling": "none",
            "scale_numeric": True,
            "estimator": LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                solver="lbfgs",
                random_state=random_state,
            ),
        },
        {
            "name": "decision_tree_balanced",
            "family": "DecisionTree",
            "resampling": "none",
            "scale_numeric": False,
            "estimator": DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=12,
                min_samples_leaf=20,
                random_state=random_state,
            ),
        },
        {
            "name": "random_forest_balanced",
            "family": "RandomForest",
            "resampling": "none",
            "scale_numeric": False,
            "estimator": RandomForestClassifier(
                n_estimators=n_trees,
                max_depth=16,
                min_samples_leaf=10,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "name": "xgboost_weighted",
            "family": "XGBoost",
            "resampling": "none",
            "scale_numeric": False,
            "estimator": XGBClassifier(
                n_estimators=120 if quick else 220,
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
            ),
        },
    ]

    # Controlled resampling experiments (fit ONLY on training split)
    if not quick:
        configs.extend(
            [
                {
                    "name": "xgboost_undersampled",
                    "family": "XGBoost",
                    "resampling": "undersample",
                    "scale_numeric": False,
                    "estimator": XGBClassifier(
                        n_estimators=220,
                        max_depth=6,
                        learning_rate=0.08,
                        min_child_weight=10,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        eval_metric="aucpr",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                },
                {
                    "name": "logistic_regression_smote",
                    "family": "LogisticRegression",
                    "resampling": "smote",
                    "scale_numeric": True,
                    "estimator": LogisticRegression(
                        max_iter=500,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                },
                {
                    "name": "random_forest_oversampled",
                    "family": "RandomForest",
                    "resampling": "oversample",
                    "scale_numeric": False,
                    "estimator": RandomForestClassifier(
                        n_estimators=120,
                        max_depth=16,
                        min_samples_leaf=10,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                },
            ]
        )

    return configs


def run_training_pipeline(
    dataset_path: Optional[Path] = None,
    nrows: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    quick: bool = False,
    threshold_objective: str = "f1",
    model_version: Optional[str] = None,
    is_real_paysim: bool = True,
    feature_mode: FeatureMode = "post_settlement_log",
    output_artifact_path: Optional[Path] = None,
    output_metadata_path: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    run_tuning: bool = True,
    precomputed_split: Optional[ChronologicalSplit] = None,
    generate_eda: bool = True,
    dataset_file_size_override: Optional[int] = None,
) -> dict[str, Any]:
    """Execute full reproducible ML workflow: validate -> split -> compare -> select -> freeze -> test."""
    mode = validate_feature_mode(feature_mode)
    settings = get_settings()
    artifact_path = output_artifact_path or settings.resolved_model_artifact_path
    metadata_path = output_metadata_path or settings.resolved_model_metadata_path
    rep_dir = reports_dir or settings.resolved_reports_dir
    fig_dir = figures_dir or settings.resolved_figures_dir
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    version = model_version or datetime.now(timezone.utc).strftime(f"{mode}_v%Y%m%d_%H%M%S")
    random_state = settings.random_state

    if precomputed_split is None:
        # 1. Load & validate
        df = load_paysim_data(path=dataset_path, nrows=nrows, require_target=True)
        if sample_fraction is not None and 0.0 < sample_fraction < 1.0:
            logger.info("Subsampling %.2f%% of rows chronologically for experiment budget.", sample_fraction * 100)
            df = df.sample(frac=sample_fraction, random_state=random_state).sort_values("step").reset_index(drop=True)

        quality_report = validate_paysim_dataframe(df, require_target=True)
        quality_report.save_json(rep_dir / "data_quality_report.json")
        if not quality_report.passed_critical_checks:
            raise RuntimeError(
                "Dataset failed critical validation checks. Review reports/data_quality_report.json."
            )

        # 2. EDA figures (generated from real loaded data, then release raw df reference)
        if generate_eda:
            generate_eda_figures(df, fig_dir)

        # 3. Chronological split (no future leakage)
        split = chronological_train_val_test_split(df, train_frac=0.70, val_frac=0.15)
        dataset_file_ref = dataset_path or settings.resolved_dataset_path
        dataset_file_size = dataset_file_ref.stat().st_size if dataset_file_ref and dataset_file_ref.is_file() else None
        del df
        gc.collect()
    else:
        split = precomputed_split
        dataset_file_size = dataset_file_size_override

    drift_stats = _compute_drift_reference_stats(split.X_train, feature_mode=mode)

    # Build two preprocessors (scaled for linear, unscaled for tree models).
    # Transform to float32 to halve matrix memory footprint on 16 GB Apple Silicon.
    prep_scaled = build_feature_preprocessor(scale_numeric=True, feature_mode=mode)
    prep_unscaled = build_feature_preprocessor(scale_numeric=False, feature_mode=mode)

    X_train_scaled = np.asarray(prep_scaled.fit_transform(split.X_train), dtype=np.float32)
    X_val_scaled = np.asarray(prep_scaled.transform(split.X_val), dtype=np.float32)
    feature_names_scaled = get_transformed_feature_names(prep_scaled)

    X_train_unscaled = np.asarray(prep_unscaled.fit_transform(split.X_train), dtype=np.float32)
    X_val_unscaled = np.asarray(prep_unscaled.transform(split.X_val), dtype=np.float32)
    feature_names_unscaled = get_transformed_feature_names(prep_unscaled)

    # 4. Controlled experiment comparison on validation set (sequential execution)
    configs = _build_experiment_configs(split.y_train, random_state=random_state, quick=quick)
    experiment_rows: list[dict[str, Any]] = []
    skipped_experiments: list[dict[str, str]] = []
    fitted_candidates: dict[str, dict[str, Any]] = {}
    val_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for cfg in configs:
        name = cfg["name"]
        use_scaled = cfg["scale_numeric"]
        X_tr = X_train_scaled if use_scaled else X_train_unscaled
        X_va = X_val_scaled if use_scaled else X_val_unscaled
        prep = prep_scaled if use_scaled else prep_unscaled
        f_names = feature_names_scaled if use_scaled else feature_names_unscaled

        # For huge datasets, SMOTE/RF oversampling on raw 4M+ rows can exceed laptop RAM.
        if cfg["resampling"] in ("smote", "oversample") and len(X_tr) > 1_000_000:
            reason = f"Skipped because training split ({len(X_tr):,} rows) exceeds 1,000,000-row RAM guard."
            logger.info("Skipping %s: %s", name, reason)
            skipped_experiments.append({"model_name": name, "reason": reason})
            continue

        X_tr_fit, y_tr_fit = _resample_training_only(X_tr, split.y_train, cfg["resampling"], random_state)
        est = cfg["estimator"]
        t0 = time.perf_counter()
        est.fit(X_tr_fit, y_tr_fit)
        train_seconds = round(time.perf_counter() - t0, 3)

        val_prob = est.predict_proba(X_va)[:, 1]
        latency_ms = _measure_inference_latency_ms(est, X_va)
        thr_result = optimize_threshold(split.y_val, val_prob, objective=threshold_objective)
        val_metrics = thr_result["validation_metrics"]

        row = {
            "model_name": name,
            "family": cfg["family"],
            "resampling": cfg["resampling"],
            "train_rows_used": int(len(y_tr_fit)),
            "train_time_s": train_seconds,
            "inference_latency_ms_per_row": latency_ms,
            "val_threshold": thr_result["best_threshold"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_fpr": val_metrics["fpr"],
            "val_fnr": val_metrics["fnr"],
            "val_brier_score": val_metrics["brier_score"],
        }
        experiment_rows.append(row)
        val_curves[name] = (split.y_val, val_prob)
        fitted_candidates[name] = {
            "estimator": est,
            "preprocessor": prep,
            "feature_names": f_names,
            "use_scaled": use_scaled,
            "threshold_result": thr_result,
            "train_time_s": train_seconds,
            "latency_ms": latency_ms,
        }
        logger.info(
            "Experiment %-30s | PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | P=%.4f | R=%.4f | t=%.2fs",
            name,
            row["val_pr_auc"],
            row["val_roc_auc"],
            row["val_f1"],
            row["val_precision"],
            row["val_recall"],
            train_seconds,
        )

    # 5. Optional targeted XGBoost tuning on validation PR-AUC
    tuning_trials: list[dict[str, Any]] = []
    if run_tuning:
        t0 = time.perf_counter()
        tuned_xgb, best_params, tuning_trials = tune_xgboost_on_validation(
            X_train_unscaled,
            split.y_train,
            X_val_unscaled,
            split.y_val,
            random_state=random_state,
            quick=quick,
        )
        train_seconds = round(time.perf_counter() - t0, 3)
        val_prob = tuned_xgb.predict_proba(X_val_unscaled)[:, 1]
        latency_ms = _measure_inference_latency_ms(tuned_xgb, X_val_unscaled)
        thr_result = optimize_threshold(split.y_val, val_prob, objective=threshold_objective)
        val_metrics = thr_result["validation_metrics"]
        name = "xgboost_tuned"
        row = {
            "model_name": name,
            "family": "XGBoost",
            "resampling": "none",
            "train_rows_used": int(len(split.y_train)),
            "train_time_s": train_seconds,
            "inference_latency_ms_per_row": latency_ms,
            "val_threshold": thr_result["best_threshold"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_fpr": val_metrics["fpr"],
            "val_fnr": val_metrics["fnr"],
            "val_brier_score": val_metrics["brier_score"],
            "best_params": best_params,
        }
        experiment_rows.append(row)
        val_curves[name] = (split.y_val, val_prob)
        fitted_candidates[name] = {
            "estimator": tuned_xgb,
            "preprocessor": prep_unscaled,
            "feature_names": feature_names_unscaled,
            "use_scaled": False,
            "threshold_result": thr_result,
            "train_time_s": train_seconds,
            "latency_ms": latency_ms,
        }

    # 6. Select champion strictly by validation PR-AUC (tie-break by validation F1)
    experiment_rows.sort(key=lambda r: (r["val_pr_auc"], r["val_f1"]), reverse=True)
    champion_name = experiment_rows[0]["model_name"]
    champ = fitted_candidates[champion_name]
    frozen_threshold = float(champ["threshold_result"]["best_threshold"])

    # 7. Final unbiased test evaluation using frozen model & frozen threshold
    # Transform split.X_test once strictly with the frozen champion preprocessor.
    X_test_final = np.asarray(champ["preprocessor"].transform(split.X_test), dtype=np.float32)
    X_train_final = X_train_scaled if champ["use_scaled"] else X_train_unscaled
    test_prob = champ["estimator"].predict_proba(X_test_final)[:, 1]
    test_metrics = compute_classification_metrics(split.y_test, test_prob, threshold=frozen_threshold)
    test_operating_points = compute_operating_point_table(split.y_test, test_prob)
    test_calibration = compute_calibration_summary(split.y_test, test_prob)

    # 8. Explainability artifacts
    global_importance = extract_global_feature_importance(
        champ["estimator"], champ["feature_names"], top_k=25
    )
    bg_rng = np.random.default_rng(random_state)
    bg_size = min(200, len(X_train_final))
    bg_idx = bg_rng.choice(len(X_train_final), size=bg_size, replace=False) if bg_size > 0 else np.array([], dtype=int)
    background_sample = X_train_final[bg_idx] if len(bg_idx) > 0 else None

    explainer = ModelExplainer(champ["estimator"], champ["feature_names"], background_matrix=background_sample)
    shap_summary: list[dict[str, Any]] = []
    shap_sample_size = min(1000, len(X_test_final))
    if shap_sample_size > 0:
        shap_idx = bg_rng.choice(len(X_test_final), size=shap_sample_size, replace=False)
        X_shap = X_test_final[shap_idx]
        shap_matrix = explainer.compute_shap_matrix(X_shap)
        if shap_matrix is not None and shap_matrix.shape[1] == len(champ["feature_names"]):
            mean_abs = np.mean(np.abs(shap_matrix), axis=0)
            order = np.argsort(mean_abs)[::-1][:20]
            shap_summary = [
                {
                    "feature": champ["feature_names"][i],
                    "mean_abs_shap": round(float(mean_abs[i]), 6),
                }
                for i in order
            ]
            plot_shap_summary(shap_matrix, X_shap, champ["feature_names"], fig_dir / "shap_summary.png")

    # 9. Evaluation plots
    plot_pr_and_roc_curves(val_curves, fig_dir)
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        fig_dir / "test_confusion_matrix.png",
        title=f"Test Confusion Matrix — {champion_name} (thr={frozen_threshold:.3f})",
    )
    plot_threshold_sensitivity(
        champ["threshold_result"]["sweep"],
        frozen_threshold,
        fig_dir / "validation_threshold_sensitivity.png",
    )
    plot_feature_importance(
        global_importance,
        fig_dir / "feature_importance.png",
        title=f"Feature Importance — {champion_name}",
    )

    # 10. Save reports & artifact bundle
    experiment_df = pd.DataFrame(experiment_rows)
    experiment_df.to_csv(rep_dir / "experiment_comparison.csv", index=False)

    evaluation_payload: dict[str, Any] = {
        "champion_model": champion_name,
        "selected_threshold": frozen_threshold,
        "threshold_objective": threshold_objective,
        "validation_metrics": champ["threshold_result"]["validation_metrics"],
        "test_metrics": test_metrics,
        "test_operating_points": test_operating_points,
        "test_calibration": test_calibration,
        "threshold_sweep": champ["threshold_result"]["sweep"],
        "experiment_comparison": experiment_rows,
        "skipped_experiments": skipped_experiments,
        "tuning_trials": tuning_trials,
        "explainer_method": explainer.method_name,
    }

    try:
        import shap  # noqa: PLC0415
        shap_version = getattr(shap, "__version__", "unknown")
    except ImportError:
        shap_version = "not_installed"

    champ_params_raw = champ["estimator"].get_params() if hasattr(champ["estimator"], "get_params") else {}
    champ_params = {
        k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
        for k, v in champ_params_raw.items()
    }

    training_metadata: dict[str, Any] = {
        "feature_mode": mode,
        "feature_availability_note": (
            "PRE_TRANSACTION: uses only fields available prior to transaction authorization; "
            "excludes newbalanceOrig, newbalanceDest, and all post-transaction derived features."
            if mode == "pre_transaction"
            else "POST_SETTLEMENT_LOG: includes post-transaction settled balance fields "
            "(newbalanceOrig, newbalanceDest) and simulator balance-error features. "
            "NOT available before transaction authorization."
        ),
        "dataset_source": "PaySim (PS_20174392719_1491204439457_log.csv)" if is_real_paysim else "SYNTHETIC_TEST_FIXTURE",
        "dataset_file_size_bytes": dataset_file_size,
        "is_real_paysim": is_real_paysim,
        "nrows_limit": nrows,
        "sample_fraction": sample_fraction,
        "total_rows_loaded": int(split.metadata["train_rows"] + split.metadata["val_rows"] + split.metadata["test_rows"]),
        "split": split.metadata,
        "random_state": random_state,
        "quick_mode": quick,
        "scaled_numeric": champ["use_scaled"],
        "matrix_dtype": "float32",
        "excluded_leakage_columns": (
            ["isFlaggedFraud", "isFraud", "newbalanceOrig", "newbalanceDest"]
            if mode == "pre_transaction"
            else ["isFlaggedFraud", "isFraud"]
        ),
        "excluded_post_transaction_features": (
            list(POST_SETTLEMENT_ONLY_FEATURES) if mode == "pre_transaction" else []
        ),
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
        "train_time_s": champ["train_time_s"],
        "inference_latency_ms_per_row": champ["latency_ms"],
        "synthetic_dataset_limitation": (
            "PaySim is a synthetic mobile-money simulation. Reported metrics do not "
            "establish production performance on real banking transactions."
        ),
    }

    (rep_dir / "evaluation_report.json").write_text(
        json.dumps({"training_metadata": training_metadata, **evaluation_payload}, indent=2),
        encoding="utf-8",
    )

    sidecar = save_model_bundle(
        estimator=champ["estimator"],
        preprocessor=champ["preprocessor"],
        feature_names=champ["feature_names"],
        threshold=frozen_threshold,
        model_name=champion_name,
        model_version=version,
        training_metadata=training_metadata,
        evaluation_metrics=evaluation_payload,
        global_feature_importance=global_importance,
        shap_summary=shap_summary,
        drift_reference_stats=drift_stats,
        background_sample=background_sample,
        artifact_path=artifact_path,
        metadata_path=metadata_path,
    )
    logger.info(
        "Training complete [%s]! Champion=%s | Test PR-AUC=%.4f | Test ROC-AUC=%.4f | Test F1=%.4f",
        mode,
        champion_name,
        test_metrics["pr_auc"],
        test_metrics["roc_auc"],
        test_metrics["f1"],
    )
    # Release large training matrices before returning (important for sequential ablation runs)
    del X_train_scaled, X_val_scaled, X_train_unscaled, X_val_unscaled, X_test_final, fitted_candidates
    gc.collect()
    return sidecar
