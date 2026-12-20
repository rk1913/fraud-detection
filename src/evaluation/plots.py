"""Publication-quality EDA and model evaluation visualization helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", output_path)
    return output_path


def generate_eda_figures(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate core exploratory data analysis plots from an actual PaySim DataFrame."""
    saved: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution (log scale)
    if "isFraud" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df["isFraud"].value_counts().sort_index()
        labels = ["Legitimate (0)" if k == 0 else "Fraud (1)" for k in counts.index]
        colors = ["#2563EB", "#DC2626"]
        bars = ax.bar(labels, counts.values, color=colors[: len(labels)])
        ax.set_yscale("log")
        ax.set_title("Transaction Class Distribution (Log Scale)")
        ax.set_ylabel("Count (log scale)")
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}", ha="center", va="bottom", fontsize=9)
        saved.append(_save_fig(fig, output_dir / "eda_class_distribution.png"))

    # 2. Fraud by transaction type
    if "type" in df.columns and "isFraud" in df.columns:
        grp = (
            df.assign(_type=df["type"].astype(str))
            .groupby("_type", observed=True)["isFraud"]
            .agg(total="count", fraud="sum")
            .sort_values("total", ascending=False)
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].bar(grp.index, grp["total"], color="#3B82F6")
        axes[0].set_title("Transaction Volume by Type")
        axes[0].set_yscale("log")
        axes[0].tick_params(axis="x", rotation=25)
        axes[1].bar(grp.index, grp["fraud"], color="#DC2626")
        axes[1].set_title("Fraud Count by Transaction Type")
        axes[1].tick_params(axis="x", rotation=25)
        saved.append(_save_fig(fig, output_dir / "eda_fraud_by_type.png"))

    # 3. Log amount distribution: fraud vs legitimate
    if "amount" in df.columns and "isFraud" in df.columns:
        sample = df.sample(n=min(len(df), 200_000), random_state=42) if len(df) > 200_000 else df
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for label, name, color in ((0, "Legitimate", "#2563EB"), (1, "Fraud", "#DC2626")):
            vals = np.log1p(sample.loc[sample["isFraud"] == label, "amount"].clip(lower=0))
            if len(vals) > 0:
                ax.hist(vals, bins=50, density=True, alpha=0.55, label=name, color=color)
        ax.set_title("Log1p Transaction Amount Distribution (Sampled)")
        ax.set_xlabel("log1p(amount)")
        ax.set_ylabel("Density")
        ax.legend()
        saved.append(_save_fig(fig, output_dir / "eda_amount_distribution.png"))

    # 4. Time-step distribution of fraud
    if "step" in df.columns and "isFraud" in df.columns:
        fraud_steps = df.loc[df["isFraud"] == 1, "step"]
        total_steps = df.groupby("step").size()
        fraud_by_step = fraud_steps.value_counts().sort_index()
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(total_steps.index, total_steps.values, color="#2563EB", linewidth=0.9)
        axes[0].set_title("Total Transactions per Hour Step")
        axes[0].set_ylabel("Count")
        axes[1].plot(fraud_by_step.index, fraud_by_step.values, color="#DC2626", linewidth=0.9)
        axes[1].set_title("Fraudulent Transactions per Hour Step")
        axes[1].set_xlabel("Step (1 step = 1 hour)")
        axes[1].set_ylabel("Fraud Count")
        saved.append(_save_fig(fig, output_dir / "eda_time_step_distribution.png"))

    # 5. Correlation heatmap of core numeric columns
    num_cols = [
        c for c in ("step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud")
        if c in df.columns
    ]
    if len(num_cols) >= 3:
        sample = df[num_cols].sample(n=min(len(df), 100_000), random_state=42) if len(df) > 100_000 else df[num_cols]
        corr = sample.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Numeric Feature Correlation Matrix (Sampled)")
        saved.append(_save_fig(fig, output_dir / "eda_correlation_matrix.png"))

    return saved


def plot_confusion_matrix(
    cm: dict[str, int],
    output_path: Path,
    title: str = "Confusion Matrix (Test Set)",
) -> Path:
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Legitimate", "Fraud"])
    disp.plot(ax=ax, cmap="Blues", values_format=",d", colorbar=False)
    ax.set_title(title)
    return _save_fig(fig, output_path)


def plot_pr_and_roc_curves(
    model_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
) -> list[Path]:
    """Plot comparative Precision-Recall and ROC curves across models."""
    saved: list[Path] = []
    if not model_curves:
        return saved

    # Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, (y_true, y_prob) in model_curves.items():
        if len(np.unique(y_true)) < 2:
            continue
        p, r, _ = precision_recall_curve(y_true, y_prob)
        ax.plot(r, p, linewidth=1.8, label=name)
    ax.set_title("Precision-Recall Curves (Validation Comparison)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    saved.append(_save_fig(fig, output_dir / "model_pr_curves.png"))

    # ROC Curve
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, (y_true, y_prob) in model_curves.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, linewidth=1.8, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title("ROC Curves (Validation Comparison)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    saved.append(_save_fig(fig, output_dir / "model_roc_curves.png"))

    return saved


def plot_threshold_sensitivity(
    sweep: list[dict[str, float]],
    selected_threshold: float,
    output_path: Path,
) -> Optional[Path]:
    if not sweep:
        return None
    df = pd.DataFrame(sweep)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["threshold"], df["precision"], label="Precision", linewidth=1.8)
    ax.plot(df["threshold"], df["recall"], label="Recall", linewidth=1.8)
    ax.plot(df["threshold"], df["f1"], label="F1-Score", linewidth=1.8)
    ax.axvline(selected_threshold, color="#DC2626", linestyle="--", label=f"Selected = {selected_threshold:.3f}")
    ax.set_title("Threshold Sensitivity (Validation Set)")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    return _save_fig(fig, output_path)


def plot_feature_importance(
    importance_items: list[dict[str, Any]],
    output_path: Path,
    title: str = "Top Feature Importances",
    top_k: int = 15,
) -> Optional[Path]:
    if not importance_items:
        return None
    items = importance_items[:top_k][::-1]
    labels = [it["feature"] for it in items]
    values = [it["importance"] for it in items]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(items))))
    ax.barh(labels, values, color="#2563EB")
    ax.set_title(title)
    ax.set_xlabel("Normalized Importance")
    return _save_fig(fig, output_path)


def plot_shap_summary(
    shap_matrix: np.ndarray,
    X_sample: np.ndarray,
    feature_names: list[str],
    output_path: Path,
) -> Optional[Path]:
    try:
        import shap  # noqa: PLC0415

        fig = plt.figure(figsize=(9, 6))
        shap.summary_plot(
            shap_matrix,
            X_sample,
            feature_names=feature_names,
            show=False,
            max_display=15,
        )
        fig = plt.gcf()
        return _save_fig(fig, output_path)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not render SHAP summary plot: %s", exc)
        plt.close("all")
        return None
