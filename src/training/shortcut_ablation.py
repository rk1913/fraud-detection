"""Rigorous PRE_TRANSACTION shortcut ablation study on PaySim.

Tests whether near-perfect PaySim performance persists when removing direct
and indirect full-sender-balance-draining features under an identical
chronological split, identical candidate models, validation-only threshold
selection, and single frozen test evaluation per experiment.

Preserves the original CSV, historical reports, and existing artifacts in
``models/artifacts/pre_transaction/`` and ``models/artifacts/post_settlement_log/``.
"""

from __future__ import annotations

import gc
import json
import logging
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import imblearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import VALID_TRANSACTION_TYPES, get_settings
from src.data.load_data import DatasetNotFoundError, load_paysim_data, resolve_dataset_path
from src.data.validate_data import validate_paysim_dataframe
from src.evaluation.explainability import ModelExplainer, extract_global_feature_importance
from src.evaluation.metrics import (
    compute_calibration_summary,
    compute_classification_metrics,
    compute_operating_point_table,
    optimize_threshold,
)
from src.evaluation.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_shap_summary,
)
from src.features.feature_engineering import (
    PRE_TRANSACTION_NUMERIC_FEATURES,
    TYPE_FEATURE_COLUMN,
    PaySimFeatureEngineer,
)
from src.features.preprocessing import (
    chronological_train_val_test_split,
    get_transformed_feature_names,
)
from src.training.train import (
    _build_experiment_configs,
    _measure_inference_latency_ms,
    _resample_training_only,
)
from src.training.tune import tune_xgboost_on_validation

logger = logging.getLogger(__name__)


# Explicitly documented feature sets (all strictly subsets of PRE_TRANSACTION)
SHORTCUT_EXPERIMENTS: tuple[dict[str, Any], ...] = (
    {
        "id": "baseline",
        "label": "BASELINE",
        "description": "Reproduces the full 21-feature PRE_TRANSACTION baseline.",
        "numeric_features": list(PRE_TRANSACTION_NUMERIC_FEATURES),
        "excluded_from_baseline": [],
        "rationale": "Reference point matching the prior PRE_TRANSACTION experiment.",
    },
    {
        "id": "remove_full_balance_match",
        "label": "REMOVE_FULL_BALANCE_MATCH",
        "description": "Removes only the exact-match shortcut `amount_equals_old_balance_org`.",
        "numeric_features": [
            f for f in PRE_TRANSACTION_NUMERIC_FEATURES if f != "amount_equals_old_balance_org"
        ],
        "excluded_from_baseline": ["amount_equals_old_balance_org"],
        "rationale": (
            "Directly ablates the #1 global coefficient verified to hold for 8,018/8,213 frauds "
            "and 0 legitimate TRANSFER/CASH_OUT rows. Leaves indirect encodings "
            "(`amount_to_old_balance_org_ratio`, `amount_exceeds_old_balance_org`) intact "
            "to measure whether models reconstruct the shortcut."
        ),
    },
    {
        "id": "remove_balance_draining",
        "label": "REMOVE_BALANCE_DRAINING",
        "description": (
            "Removes all direct and indirect features encoding full sender balance draining."
        ),
        "numeric_features": [
            f
            for f in PRE_TRANSACTION_NUMERIC_FEATURES
            if f
            not in (
                "amount_equals_old_balance_org",
                "amount_exceeds_old_balance_org",
                "org_balance_was_zero",
                "amount_to_old_balance_org_ratio",
            )
        ],
        "excluded_from_baseline": [
            "amount_equals_old_balance_org",
            "amount_exceeds_old_balance_org",
            "org_balance_was_zero",
            "amount_to_old_balance_org_ratio",
        ],
        "rationale": (
            "Removes both explicit flags (`amount_equals_old_balance_org`, "
            "`amount_exceeds_old_balance_org`, `org_balance_was_zero`) AND the continuous "
            "ratio `amount_to_old_balance_org_ratio` because ratio == 1.0 directly encodes "
            "full balance emptying."
        ),
    },
    {
        "id": "strict_pre_transaction",
        "label": "STRICT_PRE_TRANSACTION",
        "description": (
            "Conservative raw core feature set: transaction type, amount, sender pre-tx "
            "balance, receiver pre-tx balance, and cyclical transaction time."
        ),
        "numeric_features": [
            "amount",
            "oldbalanceOrg",
            "oldbalanceDest",
            "hour_of_day",
            "hour_sin",
            "hour_cos",
        ],
        "excluded_from_baseline": [
            f
            for f in PRE_TRANSACTION_NUMERIC_FEATURES
            if f
            not in (
                "amount",
                "oldbalanceOrg",
                "oldbalanceDest",
                "hour_of_day",
                "hour_sin",
                "hour_cos",
            )
        ],
        "rationale": (
            "Removes every engineered ratio, log transform, binary balance flag, and "
            "`dest_is_merchant` (verified 100% redundant with `type_PAYMENT`). Tests what "
            "models can learn solely from minimal raw pre-authorization fields."
        ),
    },
)


def _peak_rss_mb() -> float:
    """Return process peak RSS in MB (macOS reports ru_maxrss in bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(rss / (1024 * 1024)), 2)
    return round(float(rss / 1024), 2)


def _build_subset_preprocessor(numeric_features: list[str], scale_numeric: bool) -> Pipeline:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", RobustScaler()))
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=[list(VALID_TRANSACTION_TYPES)],
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    ct = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), list(numeric_features)),
            ("cat", cat_pipe, [TYPE_FEATURE_COLUMN]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("feature_engineering", PaySimFeatureEngineer(feature_mode="pre_transaction")),
            ("column_transform", ct),
        ]
    )


def _calibration_error(cal: dict[str, list[float]]) -> dict[str, Any]:
    pt = cal.get("prob_true", [])
    pp = cal.get("prob_pred", [])
    if not pt or len(pt) != len(pp):
        return {"mean_abs_error": None, "max_abs_error": None, "bins": 0}
    gaps = [abs(a - b) for a, b in zip(pt, pp)]
    return {
        "mean_abs_error": round(float(sum(gaps) / len(gaps)), 6),
        "max_abs_error": round(float(max(gaps)), 6),
        "bins": len(gaps),
    }


def _generate_comparison_plots(
    experiments: list[dict[str, Any]],
    output_dir: Path,
) -> list[Path]:
    """Generate side-by-side shortcut ablation comparison plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    labels = [e["label"] for e in experiments]
    x = np.arange(len(labels))

    # 1. Core ranking & thresholded metrics comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.2
    metric_specs = (
        ("test_pr_auc", "PR-AUC", "#2563EB"),
        ("test_roc_auc", "ROC-AUC", "#0EA5E9"),
        ("test_precision", "Precision", "#16A34A"),
        ("test_recall", "Recall", "#DC2626"),
    )
    for idx, (key, title, color) in enumerate(metric_specs):
        vals = [e["test_metrics"][key.removeprefix("test_")] for e in experiments]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=title, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score (Frozen Test Set)")
    ax.set_title("PRE_TRANSACTION Shortcut Ablation — Frozen Test Metrics")
    ax.legend(loc="lower left", ncol=4)
    fig.tight_layout()
    p1 = output_dir / "shortcut_ablation_metrics.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. F1 & Brier score / FPR dual panel
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    f1_vals = [e["test_metrics"]["f1"] for e in experiments]
    axes[0].bar(labels, f1_vals, color="#7C3AED")
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_title("Frozen Test F1-Score")
    axes[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(f1_vals):
        axes[0].text(i, v + 0.015, f"{v:.4f}", ha="center", fontsize=8)

    brier_vals = [e["test_metrics"]["brier_score"] for e in experiments]
    axes[1].bar(labels, brier_vals, color="#D97706")
    axes[1].set_title("Frozen Test Brier Score (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=20)
    for i, v in enumerate(brier_vals):
        axes[1].text(i, v, f"{v:.5f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    p2 = output_dir / "shortcut_ablation_f1_brier.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Delta vs BASELINE
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    metrics = ("pr_auc", "precision", "recall", "f1")
    colors = ("#2563EB", "#16A34A", "#DC2626", "#7C3AED")
    w = 0.2
    for idx, (m, c) in enumerate(zip(metrics, colors)):
        dvals = [e["delta_vs_baseline"][m] for e in experiments]
        ax.bar(x + (idx - 1.5) * w, dvals, w, label=m.upper(), color=c)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Delta vs BASELINE (Test Set)")
    ax.set_title("Performance Change Relative to BASELINE")
    ax.legend(ncol=4)
    fig.tight_layout()
    p3 = output_dir / "shortcut_ablation_deltas.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved


def _render_shortcut_markdown(report: dict[str, Any]) -> str:
    split = report["shared_split"]
    exps = report["experiments"]

    lines = [
        "# PRE_TRANSACTION Shortcut Ablation Study",
        "",
        f"> **Generated:** `{report['generated_at']}`  ",
        f"> **Dataset Source:** `{report['dataset_source']}` (`{report['dataset_file_size_bytes']:,}` bytes)  ",
        f"> **Real PaySim Verified:** `{report['is_real_paysim']}`  ",
        f"> **Total Wall Time:** `{report['total_runtime_s']:.2f} s` | **Peak RSS:** `{report['peak_rss_mb']:.1f} MB`  ",
        "> **Scope Disclaimer:** PaySim is a synthetic mobile-money simulation. None of these "
        "experiments represent live banking production performance.",
        "",
        "## 1. Objective & Hypothesis",
        "",
        "Determine whether PaySim's near-perfect `PRE_TRANSACTION` metrics reflect genuine "
        "behavioral fraud detection or heavy reliance on PaySim simulator-specific full-balance-"
        "draining rules (`amount == oldbalanceOrg`).",
        "",
        "## 2. Shared Chronological Split (Unchanged From Prior Experiments)",
        "",
        "| Partition | Rows | Fraud Count | Fraud Rate | Step Range |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| Train | {split['train_rows']:,} | {split['train_fraud']:,} | {split['train_fraud_rate']*100:.4f}% | {split['train_step_range']} |",
        f"| Validation | {split['val_rows']:,} | {split['val_fraud']:,} | {split['val_fraud_rate']*100:.4f}% | {split['val_step_range']} |",
        f"| Test | {split['test_rows']:,} | {split['test_fraud']:,} | {split['test_fraud_rate']*100:.4f}% | {split['test_step_range']} |",
        "",
        "## 3. Feature Sets Included & Excluded",
        "",
        "| Experiment | Features | Numeric Included | Excluded vs Baseline |",
        "| --- | ---: | --- | --- |",
    ]
    for e in exps:
        inc = ", ".join(f"`{f}`" for f in e["included_numeric_features"])
        exc = ", ".join(f"`{f}`" for f in e["excluded_from_baseline"]) or "None"
        lines.append(f"| `{e['label']}` | {e['feature_count']} | {inc} | {exc} |")

    lines.extend(
        [
            "",
            "## 4. Frozen Test Set Results (Champion Selected on Validation Only)",
            "",
            "| Experiment | Champion | Thr | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | FNR | Brier | Cal MAE | Runtime (s) | Peak RSS (MB) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for e in exps:
        tm = e["test_metrics"]
        lines.append(
            f"| `{e['label']}` | `{e['champion_model']}` | {e['selected_threshold']:.4f} | "
            f"{tm['pr_auc']:.4f} | {tm['roc_auc']:.4f} | {tm['precision']:.4f} | "
            f"{tm['recall']:.4f} | {tm['f1']:.4f} | {tm['fpr']:.6f} | {tm['fnr']:.6f} | "
            f"{tm['brier_score']:.6f} | {e['calibration_error']['mean_abs_error']} | "
            f"{e['runtime_s']:.2f} | {e['peak_rss_mb']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Performance Change Relative to BASELINE (Frozen Test Set)",
            "",
            "| Experiment | Δ PR-AUC | Δ ROC-AUC | Δ Precision | Δ Recall | Δ F1 | Δ FPR | Δ Brier |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for e in exps:
        d = e["delta_vs_baseline"]
        lines.append(
            f"| `{e['label']}` | {d['pr_auc']:+.4f} | {d['roc_auc']:+.4f} | "
            f"{d['precision']:+.4f} | {d['recall']:+.4f} | {d['f1']:+.4f} | "
            f"{d['fpr']:+.6f} | {d['brier_score']:+.6f} |"
        )

    lines.extend(["", "## 6. Confusion Matrices & Per-Experiment Model Comparisons", ""])
    for e in exps:
        cm = e["test_metrics"]["confusion_matrix"]
        lines.extend(
            [
                f"### `{e['label']}` — `{e['champion_model']}` (`{e['feature_count']}` features)",
                "",
                f"- **Rationale:** {e['rationale']}",
                f"- **Test Confusion Matrix:** `TN={cm['tn']:,}`, `FP={cm['fp']:,}`, `FN={cm['fn']:,}`, `TP={cm['tp']:,}`",
                f"- **Explainer:** `{e['explainer_method']}`",
                "",
                "| Model | Resampling | Val PR-AUC | Val F1 | Val Precision | Val Recall | Train (s) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in e["validation_comparison"]:
            lines.append(
                f"| `{row['model_name']}` | `{row['resampling']}` | {row['val_pr_auc']:.4f} | "
                f"{row['val_f1']:.4f} | {row['val_precision']:.4f} | {row['val_recall']:.4f} | "
                f"{row['train_time_s']:.2f} |"
            )

        lines.extend(["", "**Top Global Feature Importances (Champion):**", ""])
        for item in e["global_feature_importance"][:8]:
            lines.append(
                f"- `{item['feature']}`: {item['importance']:.4f} ({item['method']})"
            )

        if e["shap_summary"]:
            lines.extend(["", "**Top SHAP Mean |Contribution| (Sampled Test Set, n<=1000):**", ""])
            for item in e["shap_summary"][:8]:
                lines.append(f"- `{item['feature']}`: {item['mean_abs_shap']:.6f}")
        lines.append("")

    lines.extend(
        [
            "## 7. Comparison Plots",
            "",
            "- `reports/figures/shortcut_ablation/shortcut_ablation_metrics.png`",
            "- `reports/figures/shortcut_ablation/shortcut_ablation_f1_brier.png`",
            "- `reports/figures/shortcut_ablation/shortcut_ablation_deltas.png`",
            "- Per-experiment SHAP & feature importance figures in `reports/figures/shortcut_ablation/<experiment_id>/`",
            "",
            "## 8. Shortcut Investigation & Key Takeaways",
            "",
            "- Compare whether removing `amount_equals_old_balance_org` alone collapses performance "
            "or whether models reconstruct the same rule via `amount_to_old_balance_org_ratio`, "
            "`amount_exceeds_old_balance_org`, or raw `(amount, oldbalanceOrg)` interactions.",
            "- Compare linear (`LogisticRegression`) vs. nonlinear (`DecisionTree`, `RandomForest`, `XGBoost`) "
            "validation scores inside `STRICT_PRE_TRANSACTION` to detect whether tree splits approximate "
            "the diagonal `amount == oldbalanceOrg` boundary directly from raw columns.",
            "- Remember that PaySim is synthetic: strong scores even after feature removal may still "
            "reflect PaySim's simplified agent-based transaction generation.",
            "",
        ]
    )
    return "\n".join(lines)


def run_shortcut_ablation(
    dataset_path: Optional[Path] = None,
    nrows: Optional[int] = None,
    quick: bool = False,
    run_tuning: bool = True,
    threshold_objective: str = "f1",
    is_real_paysim: bool = True,
    base_reports_dir: Optional[Path] = None,
    base_artifacts_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute the 4-way PRE_TRANSACTION shortcut ablation study."""
    overall_start = time.perf_counter()
    settings = get_settings()
    csv_path = resolve_dataset_path(dataset_path)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        raise DatasetNotFoundError(
            f"PaySim CSV not found or empty at: {csv_path}\n"
            "Shortcut ablation refused to run without the real dataset."
        )

    rep_root = base_reports_dir or settings.resolved_reports_dir
    art_root = base_artifacts_dir or (settings.resolved_model_artifact_path.parent / "shortcut_ablation")
    fig_root = rep_root / "figures" / "shortcut_ablation"
    rep_root.mkdir(parents=True, exist_ok=True)
    art_root.mkdir(parents=True, exist_ok=True)
    fig_root.mkdir(parents=True, exist_ok=True)

    random_state = settings.random_state
    file_size = csv_path.stat().st_size

    # Load, validate, and construct exact same chronological split as prior dual-mode ablation
    df = load_paysim_data(path=csv_path, nrows=nrows, require_target=True)
    quality_report = validate_paysim_dataframe(df, require_target=True)
    if not quality_report.passed_critical_checks:
        raise RuntimeError("Dataset failed critical validation checks.")

    split = chronological_train_val_test_split(df, train_frac=0.70, val_frac=0.15)
    del df
    gc.collect()

    # Engineer BASELINE PRE_TRANSACTION matrices once & slice cleanly for strict subsets
    base_prep_scaled = _build_subset_preprocessor(list(PRE_TRANSACTION_NUMERIC_FEATURES), scale_numeric=True)
    base_prep_unscaled = _build_subset_preprocessor(list(PRE_TRANSACTION_NUMERIC_FEATURES), scale_numeric=False)

    X_tr_sc_full = np.asarray(base_prep_scaled.fit_transform(split.X_train), dtype=np.float32)
    X_va_sc_full = np.asarray(base_prep_scaled.transform(split.X_val), dtype=np.float32)
    base_names_sc = get_transformed_feature_names(base_prep_scaled)

    X_tr_un_full = np.asarray(base_prep_unscaled.fit_transform(split.X_train), dtype=np.float32)
    X_va_un_full = np.asarray(base_prep_unscaled.transform(split.X_val), dtype=np.float32)
    base_names_un = get_transformed_feature_names(base_prep_unscaled)

    type_onehot_names = [f"type_{t}" for t in VALID_TRANSACTION_TYPES]
    experiment_results: list[dict[str, Any]] = []
    lib_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "imbalanced_learn": imblearn.__version__,
    }

    for exp_spec in SHORTCUT_EXPERIMENTS:
        exp_t0 = time.perf_counter()
        exp_id = exp_spec["id"]
        exp_label = exp_spec["label"]
        num_feats = list(exp_spec["numeric_features"])
        keep_names = [*num_feats, *type_onehot_names]

        sc_idx = [base_names_sc.index(n) for n in keep_names]
        un_idx = [base_names_un.index(n) for n in keep_names]
        assert sc_idx == un_idx, "Scaled and unscaled feature order diverged!"

        X_tr_sc = X_tr_sc_full[:, sc_idx]
        X_va_sc = X_va_sc_full[:, sc_idx]
        X_tr_un = X_tr_un_full[:, un_idx]
        X_va_un = X_va_un_full[:, un_idx]

        logger.info("=== Shortcut Ablation [%s] (%d features) ===", exp_label, len(keep_names))
        configs = _build_experiment_configs(split.y_train, random_state=random_state, quick=quick)
        val_rows: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        candidates: dict[str, dict[str, Any]] = {}

        for cfg in configs:
            name = cfg["name"]
            use_scaled = cfg["scale_numeric"]
            X_tr = X_tr_sc if use_scaled else X_tr_un
            X_va = X_va_sc if use_scaled else X_va_un

            if cfg["resampling"] in ("smote", "oversample") and len(X_tr) > 1_000_000:
                reason = f"Skipped because training split ({len(X_tr):,} rows) exceeds 1,000,000-row RAM guard."
                skipped.append({"model_name": name, "reason": reason})
                continue

            X_fit, y_fit = _resample_training_only(X_tr, split.y_train, cfg["resampling"], random_state)
            est = cfg["estimator"]
            t0 = time.perf_counter()
            est.fit(X_fit, y_fit)
            train_s = round(time.perf_counter() - t0, 3)

            val_prob = est.predict_proba(X_va)[:, 1]
            lat_ms = _measure_inference_latency_ms(est, X_va)
            thr_res = optimize_threshold(split.y_val, val_prob, objective=threshold_objective)
            vm = thr_res["validation_metrics"]
            val_rows.append(
                {
                    "model_name": name,
                    "family": cfg["family"],
                    "resampling": cfg["resampling"],
                    "train_rows_used": int(len(y_fit)),
                    "train_time_s": train_s,
                    "inference_latency_ms_per_row": lat_ms,
                    "val_threshold": thr_res["best_threshold"],
                    "val_pr_auc": vm["pr_auc"],
                    "val_roc_auc": vm["roc_auc"],
                    "val_precision": vm["precision"],
                    "val_recall": vm["recall"],
                    "val_f1": vm["f1"],
                    "val_fpr": vm["fpr"],
                    "val_fnr": vm["fnr"],
                    "val_brier_score": vm["brier_score"],
                }
            )
            candidates[name] = {
                "estimator": est,
                "use_scaled": use_scaled,
                "thr_res": thr_res,
                "train_s": train_s,
                "lat_ms": lat_ms,
            }
            logger.info(
                "[%s] %-30s | val PR-AUC=%.4f | F1=%.4f | P=%.4f | R=%.4f | t=%.2fs",
                exp_label,
                name,
                vm["pr_auc"],
                vm["f1"],
                vm["precision"],
                vm["recall"],
                train_s,
            )

        tuning_trials: list[dict[str, Any]] = []
        if run_tuning:
            t0 = time.perf_counter()
            tuned_xgb, best_params, tuning_trials = tune_xgboost_on_validation(
                X_tr_un,
                split.y_train,
                X_va_un,
                split.y_val,
                random_state=random_state,
                quick=quick,
            )
            train_s = round(time.perf_counter() - t0, 3)
            val_prob = tuned_xgb.predict_proba(X_va_un)[:, 1]
            lat_ms = _measure_inference_latency_ms(tuned_xgb, X_va_un)
            thr_res = optimize_threshold(split.y_val, val_prob, objective=threshold_objective)
            vm = thr_res["validation_metrics"]
            val_rows.append(
                {
                    "model_name": "xgboost_tuned",
                    "family": "XGBoost",
                    "resampling": "none",
                    "train_rows_used": int(len(split.y_train)),
                    "train_time_s": train_s,
                    "inference_latency_ms_per_row": lat_ms,
                    "val_threshold": thr_res["best_threshold"],
                    "val_pr_auc": vm["pr_auc"],
                    "val_roc_auc": vm["roc_auc"],
                    "val_precision": vm["precision"],
                    "val_recall": vm["recall"],
                    "val_f1": vm["f1"],
                    "val_fpr": vm["fpr"],
                    "val_fnr": vm["fnr"],
                    "val_brier_score": vm["brier_score"],
                    "best_params": best_params,
                }
            )
            candidates["xgboost_tuned"] = {
                "estimator": tuned_xgb,
                "use_scaled": False,
                "thr_res": thr_res,
                "train_s": train_s,
                "lat_ms": lat_ms,
            }

        # Select champion strictly on validation (PR-AUC, tie-break F1)
        val_rows.sort(key=lambda r: (r["val_pr_auc"], r["val_f1"]), reverse=True)
        champ_name = val_rows[0]["model_name"]
        champ = candidates[champ_name]
        frozen_thr = float(champ["thr_res"]["best_threshold"])

        # Fit standalone subset preprocessor ONLY on split.X_train for clean metadata/test scoring
        sub_prep = _build_subset_preprocessor(num_feats, scale_numeric=champ["use_scaled"])
        sub_prep.fit(split.X_train)
        X_te_final = np.asarray(sub_prep.transform(split.X_test), dtype=np.float32)

        test_prob = champ["estimator"].predict_proba(X_te_final)[:, 1]
        test_metrics = compute_classification_metrics(split.y_test, test_prob, threshold=frozen_thr)
        test_op = compute_operating_point_table(split.y_test, test_prob)
        test_cal = compute_calibration_summary(split.y_test, test_prob)

        # Global importance & SHAP
        global_imp = extract_global_feature_importance(champ["estimator"], keep_names, top_k=25)
        bg_rng = np.random.default_rng(random_state)
        X_tr_champ = X_tr_sc if champ["use_scaled"] else X_tr_un
        bg_size = min(200, len(X_tr_champ))
        bg_sample = X_tr_champ[bg_rng.choice(len(X_tr_champ), size=bg_size, replace=False)] if bg_size > 0 else None

        explainer = ModelExplainer(champ["estimator"], keep_names, background_matrix=bg_sample)
        shap_summary: list[dict[str, Any]] = []
        exp_fig_dir = fig_root / exp_id
        exp_fig_dir.mkdir(parents=True, exist_ok=True)
        shap_size = min(1000, len(X_te_final))
        if shap_size > 0:
            X_shap = X_te_final[bg_rng.choice(len(X_te_final), size=shap_size, replace=False)]
            shap_mat = explainer.compute_shap_matrix(X_shap)
            if shap_mat is not None and shap_mat.shape[1] == len(keep_names):
                mean_abs = np.mean(np.abs(shap_mat), axis=0)
                order = np.argsort(mean_abs)[::-1][:20]
                shap_summary = [
                    {"feature": keep_names[i], "mean_abs_shap": round(float(mean_abs[i]), 6)}
                    for i in order
                ]
                plot_shap_summary(shap_mat, X_shap, keep_names, exp_fig_dir / "shap_summary.png")

        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            exp_fig_dir / "test_confusion_matrix.png",
            title=f"{exp_label} — {champ_name} (thr={frozen_thr:.3f})",
        )
        plot_feature_importance(
            global_imp,
            exp_fig_dir / "feature_importance.png",
            title=f"Feature Importance — {exp_label} ({champ_name})",
        )

        runtime_s = round(time.perf_counter() - exp_t0, 2)
        rss_mb = _peak_rss_mb()

        champ_params_raw = champ["estimator"].get_params() if hasattr(champ["estimator"], "get_params") else {}
        champ_params = {
            k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in champ_params_raw.items()
        }

        exp_record: dict[str, Any] = {
            "id": exp_id,
            "label": exp_label,
            "description": exp_spec["description"],
            "rationale": exp_spec["rationale"],
            "feature_count": len(keep_names),
            "included_numeric_features": num_feats,
            "included_transformed_features": keep_names,
            "excluded_from_baseline": exp_spec["excluded_from_baseline"],
            "champion_model": champ_name,
            "champion_hyperparameters": champ_params,
            "selected_threshold": frozen_thr,
            "validation_metrics": champ["thr_res"]["validation_metrics"],
            "test_metrics": test_metrics,
            "test_operating_points": test_op,
            "test_calibration": test_cal,
            "calibration_error": _calibration_error(test_cal),
            "validation_comparison": val_rows,
            "skipped_experiments": skipped,
            "tuning_trials": tuning_trials,
            "global_feature_importance": global_imp,
            "shap_summary": shap_summary,
            "explainer_method": explainer.method_name,
            "runtime_s": runtime_s,
            "peak_rss_mb": rss_mb,
            "library_versions": lib_versions,
            "random_state": random_state,
            "shared_split": split.metadata,
        }

        # Persist per-experiment metadata cleanly without overwriting historical artifacts
        meta_dir = art_root / exp_id
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "model_metadata.json").write_text(json.dumps(exp_record, indent=2), encoding="utf-8")

        experiment_results.append(exp_record)
        logger.info(
            "Finished [%s] | Champ=%s | Test PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | Brier=%.6f | t=%.1fs | RSS=%.1f MB",
            exp_label,
            champ_name,
            test_metrics["pr_auc"],
            test_metrics["roc_auc"],
            test_metrics["f1"],
            test_metrics["brier_score"],
            runtime_s,
            rss_mb,
        )

        del candidates, X_te_final, sub_prep
        gc.collect()

    # Compute exact deltas relative to BASELINE
    base_tm = experiment_results[0]["test_metrics"]
    for exp_rec in experiment_results:
        tm = exp_rec["test_metrics"]
        exp_rec["delta_vs_baseline"] = {
            "pr_auc": round(float(tm["pr_auc"] - base_tm["pr_auc"]), 6),
            "roc_auc": round(float(tm["roc_auc"] - base_tm["roc_auc"]), 6),
            "precision": round(float(tm["precision"] - base_tm["precision"]), 6),
            "recall": round(float(tm["recall"] - base_tm["recall"]), 6),
            "f1": round(float(tm["f1"] - base_tm["f1"]), 6),
            "fpr": round(float(tm["fpr"] - base_tm["fpr"]), 6),
            "fnr": round(float(tm["fnr"] - base_tm["fnr"]), 6),
            "brier_score": round(float(tm["brier_score"] - base_tm["brier_score"]), 6),
        }

    comparison_plots = _generate_comparison_plots(experiment_results, fig_root)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": csv_path.name if is_real_paysim else "SYNTHETIC_TEST_FIXTURE",
        "dataset_file_size_bytes": file_size,
        "is_real_paysim": is_real_paysim,
        "quick_mode": quick,
        "run_tuning": run_tuning,
        "threshold_objective": threshold_objective,
        "random_state": random_state,
        "shared_split": split.metadata,
        "total_runtime_s": round(time.perf_counter() - overall_start, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "comparison_plots": [str(p.name) for p in comparison_plots],
        "experiments": experiment_results,
        "disclaimer": (
            "PaySim is a synthetic mobile-money simulation. None of these results "
            "represent real banking production performance."
        ),
    }

    json_path = rep_root / "shortcut_ablation.json"
    md_path = rep_root / "shortcut_ablation.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_shortcut_markdown(report), encoding="utf-8")
    logger.info("Saved %s and %s", json_path, md_path)
    return report
