"""Controlled feature-mode ablation runner: PRE_TRANSACTION vs POST_SETTLEMENT_LOG.

Guarantees:
1. Verifies dataset existence & structural integrity before running either experiment.
2. Uses a single shared chronological train/val/test split across both feature modes
   and asserts identical boundaries, row counts, and fraud counts.
3. Keeps validation and test distributions strictly untouched (preprocessing and
   resampling fit on training data only).
4. Uses identical candidate models, random seed, threshold objective, and tuning budget.
5. Generates separate model bundles, reports, and SHAP explanations per feature mode.
6. Explicitly identifies post-transaction / simulator-specific shortcut features
   appearing among the top SHAP attributions of POST_SETTLEMENT_LOG.
7. Runs modes sequentially with garbage collection to stay bounded within 16 GB RAM.
"""

from __future__ import annotations

import gc
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.config import get_settings
from src.data.load_data import DatasetNotFoundError, load_paysim_data, resolve_dataset_path
from src.data.validate_data import validate_paysim_dataframe
from src.evaluation.plots import generate_eda_figures
from src.features.feature_engineering import POST_SETTLEMENT_ONLY_FEATURES
from src.features.preprocessing import chronological_train_val_test_split
from src.training.train import run_training_pipeline

logger = logging.getLogger(__name__)


def _calibration_gap_summary(calibration: dict[str, list[float]]) -> dict[str, Any]:
    prob_true = calibration.get("prob_true", [])
    prob_pred = calibration.get("prob_pred", [])
    if not prob_true or len(prob_true) != len(prob_pred):
        return {"mean_abs_calibration_error": None, "max_abs_calibration_error": None, "bins": 0}
    gaps = [abs(t - p) for t, p in zip(prob_true, prob_pred)]
    return {
        "mean_abs_calibration_error": round(float(sum(gaps) / len(gaps)), 6),
        "max_abs_calibration_error": round(float(max(gaps)), 6),
        "bins": len(gaps),
    }


def _extract_mode_summary(sidecar: dict[str, Any]) -> dict[str, Any]:
    eval_m = sidecar["evaluation_metrics"]
    test_m = eval_m["test_metrics"]
    val_m = eval_m["validation_metrics"]
    cal = _calibration_gap_summary(eval_m.get("test_calibration", {}))
    return {
        "feature_mode": sidecar["training_metadata"]["feature_mode"],
        "model_name": sidecar["model_name"],
        "model_version": sidecar["model_version"],
        "threshold": sidecar["threshold"],
        "feature_count": len(sidecar["feature_names"]),
        "validation_pr_auc": val_m["pr_auc"],
        "validation_roc_auc": val_m["roc_auc"],
        "validation_f1": val_m["f1"],
        "test_pr_auc": test_m["pr_auc"],
        "test_roc_auc": test_m["roc_auc"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "test_fpr": test_m["fpr"],
        "test_fnr": test_m["fnr"],
        "test_brier_score": test_m["brier_score"],
        "calibration_summary": cal,
        "test_confusion_matrix": test_m["confusion_matrix"],
        "train_time_s": sidecar["training_metadata"]["train_time_s"],
        "inference_latency_ms_per_row": sidecar["training_metadata"]["inference_latency_ms_per_row"],
        "explainer_method": eval_m.get("explainer_method"),
        "top_shap_features": sidecar.get("shap_summary", [])[:10],
        "skipped_experiments": eval_m.get("skipped_experiments", []),
    }


def _identify_simulator_shortcuts(post_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Flag post-settlement / PaySim-specific shortcut features among top SHAP drivers."""
    post_only_set = set(POST_SETTLEMENT_ONLY_FEATURES)
    shortcuts: list[dict[str, Any]] = []
    for rank, item in enumerate(post_summary.get("top_shap_features", []), start=1):
        feat = item["feature"]
        if feat in post_only_set:
            shortcuts.append(
                {
                    "rank": rank,
                    "feature": feat,
                    "mean_abs_shap": item["mean_abs_shap"],
                    "reason": (
                        "Depends on post-transaction balance (newbalanceOrig/newbalanceDest); "
                        "unavailable prior to authorization and prone to PaySim simulator artifacts."
                    ),
                }
            )
    return shortcuts


def _render_ablation_markdown(report: dict[str, Any]) -> str:
    pre = report["modes"]["pre_transaction"]
    post = report["modes"]["post_settlement_log"]
    delta = report["deltas_post_minus_pre"]
    split_meta = report["shared_split"]
    shortcuts = report["simulator_shortcuts_detected"]

    lines = [
        "# Feature Mode Ablation Report",
        "",
        f"> **Generated:** `{report['generated_at']}`  ",
        f"> **Dataset Source:** `{report['dataset_source']}`  ",
        f"> **Real PaySim Verified:** `{report['is_real_paysim']}`  ",
        "> **Scope Disclaimer:** Neither experiment represents real banking production performance. "
        "PaySim is a synthetic mobile-money simulation.",
        "",
        "## 1. Shared Chronological Split (Verified Identical Across Both Modes)",
        "",
        "| Partition | Rows | Fraud Count | Fraud Rate | Step Range |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| Train | {split_meta['train_rows']:,} | {split_meta['train_fraud']:,} | {split_meta['train_fraud_rate']*100:.4f}% | {split_meta['train_step_range']} |",
        f"| Validation | {split_meta['val_rows']:,} | {split_meta['val_fraud']:,} | {split_meta['val_fraud_rate']*100:.4f}% | {split_meta['val_step_range']} |",
        f"| Test | {split_meta['test_rows']:,} | {split_meta['test_fraud']:,} | {split_meta['test_fraud_rate']*100:.4f}% | {split_meta['test_step_range']} |",
        "",
        f"Split strategy: `{split_meta['strategy']}`",
        "",
        "## 2. Frozen Test Set Comparison",
        "",
        "| Metric | PRE_TRANSACTION | POST_SETTLEMENT_LOG | Delta (Post - Pre) |",
        "| --- | ---: | ---: | ---: |",
        f"| Champion Model | `{pre['model_name']}` | `{post['model_name']}` | — |",
        f"| Feature Count | {pre['feature_count']} | {post['feature_count']} | {delta['feature_count']:+d} |",
        f"| Frozen Threshold (val-only) | {pre['threshold']:.4f} | {post['threshold']:.4f} | {delta['threshold']:+.4f} |",
        f"| **Test PR-AUC** | {pre['test_pr_auc']:.4f} | {post['test_pr_auc']:.4f} | {delta['test_pr_auc']:+.4f} |",
        f"| Test ROC-AUC | {pre['test_roc_auc']:.4f} | {post['test_roc_auc']:.4f} | {delta['test_roc_auc']:+.4f} |",
        f"| Test Precision | {pre['test_precision']:.4f} | {post['test_precision']:.4f} | {delta['test_precision']:+.4f} |",
        f"| Test Recall | {pre['test_recall']:.4f} | {post['test_recall']:.4f} | {delta['test_recall']:+.4f} |",
        f"| Test F1 | {pre['test_f1']:.4f} | {post['test_f1']:.4f} | {delta['test_f1']:+.4f} |",
        f"| Test FPR | {pre['test_fpr']:.6f} | {post['test_fpr']:.6f} | {delta['test_fpr']:+.6f} |",
        f"| Test Brier Score | {pre['test_brier_score']:.6f} | {post['test_brier_score']:.6f} | {delta['test_brier_score']:+.6f} |",
        f"| Mean Abs Calibration Error | {pre['calibration_summary']['mean_abs_calibration_error']} | {post['calibration_summary']['mean_abs_calibration_error']} | — |",
        f"| Inference Latency (ms/row) | {pre['inference_latency_ms_per_row']:.4f} | {post['inference_latency_ms_per_row']:.4f} | {delta['inference_latency_ms_per_row']:+.4f} |",
        f"| Train Time (s) | {pre['train_time_s']:.2f} | {post['train_time_s']:.2f} | — |",
        "",
        "## 3. Separate SHAP Top Attributions",
        "",
        "> Feature contributions explain model outputs statistically relative to each model's "
        "baseline; they do **not** represent causal reasons for fraud.",
        "",
        "### PRE_TRANSACTION (`reports/figures/pre_transaction/shap_summary.png`)",
        "",
        "| Rank | Feature | Mean \\|SHAP\\| |",
        "| ---: | --- | ---: |",
    ]
    for i, item in enumerate(pre["top_shap_features"], start=1):
        lines.append(f"| {i} | `{item['feature']}` | {item['mean_abs_shap']:.6f} |")

    lines.extend(
        [
            "",
            "### POST_SETTLEMENT_LOG (`reports/figures/post_settlement_log/shap_summary.png`)",
            "",
            "| Rank | Feature | Mean \\|SHAP\\| |",
            "| ---: | --- | ---: |",
        ]
    )
    for i, item in enumerate(post["top_shap_features"], start=1):
        lines.append(f"| {i} | `{item['feature']}` | {item['mean_abs_shap']:.6f} |")

    lines.extend(["", "## 4. Simulator-Specific / Post-Transaction Shortcut Signals", ""])
    if shortcuts:
        lines.append("| POST Rank | Feature | Mean \\|SHAP\\| | Why Unavailable Pre-Auth |")
        lines.append("| ---: | --- | ---: | --- |")
        for sc in shortcuts:
            lines.append(
                f"| {sc['rank']} | `{sc['feature']}` | {sc['mean_abs_shap']:.6f} | {sc['reason']} |"
            )
    else:
        lines.append("No post-settlement-only features appeared in the top 10 SHAP attributions.")

    lines.extend(
        [
            "",
            "## 5. Limitations & Interpretation",
            "",
            "- **Pre-authorization realism:** Only `PRE_TRANSACTION` reflects inputs observable before "
            "funds move. Any performance lift in `POST_SETTLEMENT_LOG` must be treated as post-settlement / "
            "simulator-artifact lift rather than achievable pre-authorization performance.",
            "- **Synthetic data caveat:** PaySim is an agent-based simulation. Neither experiment validates "
            "deployment performance on live banking payment rails.",
            "- **Delayed production labels:** Live precision/recall require verified chargeback/investigation "
            "labels that arrive days or weeks after scoring.",
            "",
        ]
    )
    return "\n".join(lines)


def run_ablation_pipeline(
    dataset_path: Optional[Path] = None,
    nrows: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    quick: bool = False,
    threshold_objective: str = "f1",
    run_tuning: bool = True,
    is_real_paysim: bool = True,
    base_reports_dir: Optional[Path] = None,
    base_artifacts_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run strictly separated PRE_TRANSACTION and POST_SETTLEMENT_LOG experiments."""
    settings = get_settings()
    csv_path = resolve_dataset_path(dataset_path)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        raise DatasetNotFoundError(
            f"Real PaySim dataset not found or empty at exact expected location:\n  {csv_path}\n"
            "Aborted ablation before training. Download from "
            "https://www.kaggle.com/datasets/ealaxi/paysim1 and place the CSV there."
        )

    rep_root = base_reports_dir or settings.resolved_reports_dir
    art_root = base_artifacts_dir or settings.resolved_model_artifact_path.parent
    rep_root.mkdir(parents=True, exist_ok=True)
    art_root.mkdir(parents=True, exist_ok=True)

    # Load, validate, generate shared EDA, and build ONE shared chronological split.
    df = load_paysim_data(path=csv_path, nrows=nrows, require_target=True)
    if sample_fraction is not None and 0.0 < sample_fraction < 1.0:
        df = (
            df.sample(frac=sample_fraction, random_state=settings.random_state)
            .sort_values("step")
            .reset_index(drop=True)
        )

    quality_report = validate_paysim_dataframe(df, require_target=True)
    quality_report.save_json(rep_root / "data_quality_report.json")
    if not quality_report.passed_critical_checks:
        raise RuntimeError(
            "Dataset failed critical integrity checks. Review reports/data_quality_report.json."
        )

    generate_eda_figures(df, rep_root / "figures")
    shared_split = chronological_train_val_test_split(df, train_frac=0.70, val_frac=0.15)
    file_size = csv_path.stat().st_size
    del df
    gc.collect()

    timestamp = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    mode_sidecars: dict[str, dict[str, Any]] = {}
    mode_summaries: dict[str, dict[str, Any]] = {}

    for mode in ("pre_transaction", "post_settlement_log"):
        logger.info("=== Running ablation mode: %s ===", mode.upper())
        mode_rep_dir = rep_root / "ablation" / mode
        mode_fig_dir = rep_root / "figures" / mode
        mode_art_dir = art_root / mode
        sidecar = run_training_pipeline(
            dataset_path=csv_path,
            nrows=nrows,
            sample_fraction=sample_fraction,
            quick=quick,
            threshold_objective=threshold_objective,
            model_version=f"{mode}_{timestamp}",
            is_real_paysim=is_real_paysim,
            feature_mode=mode,  # type: ignore[arg-type]
            output_artifact_path=mode_art_dir / "fraud_model_bundle.joblib",
            output_metadata_path=mode_art_dir / "model_metadata.json",
            reports_dir=mode_rep_dir,
            figures_dir=mode_fig_dir,
            run_tuning=run_tuning,
            precomputed_split=shared_split,
            generate_eda=False,
            dataset_file_size_override=file_size,
        )
        # Assert identical split boundaries explicitly
        assert sidecar["training_metadata"]["split"] == shared_split.metadata, (
            f"Split mismatch detected in mode {mode}!"
        )
        mode_sidecars[mode] = sidecar
        mode_summaries[mode] = _extract_mode_summary(sidecar)
        gc.collect()

    pre = mode_summaries["pre_transaction"]
    post = mode_summaries["post_settlement_log"]
    deltas = {
        "feature_count": int(post["feature_count"] - pre["feature_count"]),
        "threshold": round(float(post["threshold"] - pre["threshold"]), 6),
        "test_pr_auc": round(float(post["test_pr_auc"] - pre["test_pr_auc"]), 6),
        "test_roc_auc": round(float(post["test_roc_auc"] - pre["test_roc_auc"]), 6),
        "test_precision": round(float(post["test_precision"] - pre["test_precision"]), 6),
        "test_recall": round(float(post["test_recall"] - pre["test_recall"]), 6),
        "test_f1": round(float(post["test_f1"] - pre["test_f1"]), 6),
        "test_fpr": round(float(post["test_fpr"] - pre["test_fpr"]), 6),
        "test_brier_score": round(float(post["test_brier_score"] - pre["test_brier_score"]), 6),
        "inference_latency_ms_per_row": round(
            float(post["inference_latency_ms_per_row"] - pre["inference_latency_ms_per_row"]), 6
        ),
    }

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": str(csv_path.name) if is_real_paysim else "SYNTHETIC_TEST_FIXTURE",
        "dataset_file_size_bytes": file_size,
        "is_real_paysim": is_real_paysim,
        "quick_mode": quick,
        "run_tuning": run_tuning,
        "threshold_objective": threshold_objective,
        "random_state": settings.random_state,
        "shared_split": shared_split.metadata,
        "modes": mode_summaries,
        "deltas_post_minus_pre": deltas,
        "simulator_shortcuts_detected": _identify_simulator_shortcuts(post),
        "disclaimer": (
            "Neither experiment represents real banking production performance. "
            "PaySim is a synthetic mobile-money simulation."
        ),
    }

    json_out = rep_root / "ablation_comparison.json"
    md_out = rep_root / "feature_mode_ablation.md"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_out.write_text(_render_ablation_markdown(report), encoding="utf-8")

    logger.info("Saved ablation comparison JSON: %s", json_out)
    logger.info("Saved ablation report Markdown: %s", md_out)
    return report
