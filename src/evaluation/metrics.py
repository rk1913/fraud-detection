"""Comprehensive binary fraud-detection evaluation metrics and threshold analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classify_risk_category(
    probability: float,
    low_max: float = 0.30,
    medium_max: float = 0.70,
) -> str:
    """Map predicted fraud probability P(Y=1|X) to an operational review band."""
    if probability < low_max:
        return "LOW"
    if probability < medium_max:
        return "MEDIUM"
    return "HIGH"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 500.0,
) -> dict[str, Any]:
    """Compute imbalance-aware fraud detection metrics at a specified threshold."""
    y_true_arr = np.asarray(y_true, dtype=np.int8)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    has_both_classes = len(np.unique(y_true_arr)) == 2
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0
    brier = float(brier_score_loss(y_true_arr, y_prob_arr)) if len(y_true_arr) > 0 else 0.0

    total_cost = float(fp * false_positive_cost + fn * false_negative_cost)
    cost_per_10k = float(total_cost / max(len(y_true_arr), 1) * 10000.0)

    return {
        "threshold": round(float(threshold), 6),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "brier_score": round(brier, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "expected_cost_proxy": {
            "false_positive_cost": false_positive_cost,
            "false_negative_cost": false_negative_cost,
            "total_cost": round(total_cost, 2),
            "cost_per_10k_transactions": round(cost_per_10k, 2),
        },
        "support": {
            "total": int(len(y_true_arr)),
            "actual_fraud": int(y_true_arr.sum()),
            "predicted_fraud": int(y_pred.sum()),
        },
    }


def optimize_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    objective: str = "f1",
    min_precision: float = 0.50,
    min_recall: float = 0.70,
    false_positive_cost: float = 5.0,
    false_negative_cost: float = 500.0,
) -> dict[str, Any]:
    """Select decision threshold strictly on validation predictions.

    Supported objectives:
      - 'f1': maximize F1 score
      - 'cost': minimize expected cost (FP * fp_cost + FN * fn_cost)
      - 'recall_at_precision': maximize recall subject to precision >= min_precision
      - 'precision_at_recall': maximize precision subject to recall >= min_recall
    """
    y_true_arr = np.asarray(y_val, dtype=np.int8)
    y_prob_arr = np.clip(np.asarray(y_val_prob, dtype=np.float64), 0.0, 1.0)

    if len(np.unique(y_true_arr)) < 2:
        return {
            "best_threshold": 0.5,
            "objective": objective,
            "validation_metrics": compute_classification_metrics(y_true_arr, y_prob_arr, 0.5),
            "sweep": [],
            "note": "Validation partition lacks both classes; defaulted threshold to 0.5.",
        }

    # Build candidate threshold grid blending fixed grid, top quantiles, and low/high tails
    # so imbalanced (0.1% fraud) and weighted models (scale_pos_weight >> 1) are both covered.
    _, _, pr_thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    tail_candidates = np.array([], dtype=np.float64)
    if len(pr_thresholds) > 0:
        sample_idx = np.linspace(0, len(pr_thresholds) - 1, min(60, len(pr_thresholds)), dtype=int)
        tail_candidates = pr_thresholds[sample_idx]
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 99),
                np.quantile(y_prob_arr, np.linspace(0.90, 0.999, 25)),
                tail_candidates,
            ]
        )
    )
    grid = grid[(grid > 0.0) & (grid < 1.0)]

    sweep: list[dict[str, float]] = []
    best_threshold = 0.5
    best_score = -np.inf if objective != "cost" else np.inf

    for thr in grid:
        m = compute_classification_metrics(
            y_true_arr,
            y_prob_arr,
            threshold=float(thr),
            false_positive_cost=false_positive_cost,
            false_negative_cost=false_negative_cost,
        )
        p = m["precision"]
        r = m["recall"]
        f1 = m["f1"]
        cost = m["expected_cost_proxy"]["total_cost"]

        sweep.append(
            {
                "threshold": round(float(thr), 5),
                "precision": p,
                "recall": r,
                "f1": f1,
                "fpr": m["fpr"],
                "fnr": m["fnr"],
                "total_cost": cost,
            }
        )

        if objective == "f1":
            if f1 > best_score:
                best_score = f1
                best_threshold = float(thr)
        elif objective == "cost":
            if cost < best_score:
                best_score = cost
                best_threshold = float(thr)
        elif objective == "recall_at_precision":
            if p >= min_precision and r > best_score:
                best_score = r
                best_threshold = float(thr)
        elif objective == "precision_at_recall":
            if r >= min_recall and p > best_score:
                best_score = p
                best_threshold = float(thr)
        else:
            raise ValueError(f"Unsupported threshold optimization objective: {objective}")

    # Fallback if constrained objective had no feasible point
    if objective in ("recall_at_precision", "precision_at_recall") and best_score == -np.inf:
        best_row = max(sweep, key=lambda x: x["f1"])
        best_threshold = float(best_row["threshold"])

    val_metrics = compute_classification_metrics(
        y_true_arr,
        y_prob_arr,
        threshold=best_threshold,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )

    return {
        "best_threshold": round(float(best_threshold), 6),
        "objective": objective,
        "validation_metrics": val_metrics,
        "sweep": sweep,
    }


def compute_operating_point_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Summarize recall at target precision levels and precision at target recall levels."""
    y_true_arr = np.asarray(y_true, dtype=np.int8)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(np.unique(y_true_arr)) < 2:
        return {"recall_at_precision": {}, "precision_at_recall": {}}

    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    # align with thresholds length
    p = precisions[:-1]
    r = recalls[:-1]

    recall_at_prec: dict[str, float] = {}
    for target in (0.50, 0.75, 0.90, 0.95):
        mask = p >= target
        recall_at_prec[f"precision>={target:.2f}"] = round(float(r[mask].max()), 6) if mask.any() else 0.0

    prec_at_recall: dict[str, float] = {}
    for target in (0.50, 0.75, 0.90, 0.95):
        mask = r >= target
        prec_at_recall[f"recall>={target:.2f}"] = round(float(p[mask].max()), 6) if mask.any() else 0.0

    return {
        "recall_at_precision": recall_at_prec,
        "precision_at_recall": prec_at_recall,
    }


def compute_calibration_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """Compute binned reliability curve points for probability calibration checks."""
    y_true_arr = np.asarray(y_true, dtype=np.int8)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(np.unique(y_true_arr)) < 2:
        return {"prob_true": [], "prob_pred": []}
    prob_true, prob_pred = calibration_curve(y_true_arr, y_prob_arr, n_bins=n_bins, strategy="quantile")
    return {
        "prob_true": [round(float(v), 6) for v in prob_true],
        "prob_pred": [round(float(v), 6) for v in prob_pred],
    }
