"""Controlled hyperparameter tuning strictly within training/validation partitions."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


def tune_xgboost_on_validation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    random_state: int = 42,
    quick: bool = False,
) -> tuple[XGBClassifier, dict[str, Any], list[dict[str, Any]]]:
    """Tune regularized XGBoost hyperparameters using validation PR-AUC only.

    Never touches the test set. Uses `scale_pos_weight` derived solely from `y_train`.
    """
    neg = int((y_train == 0).sum())
    pos = max(int((y_train == 1).sum()), 1)
    spw = float(neg / pos)

    if quick:
        grid = {
            "n_estimators": [120],
            "max_depth": [4, 6],
            "learning_rate": [0.08],
            "min_child_weight": [5],
            "subsample": [0.85],
            "colsample_bytree": [0.85],
            "reg_lambda": [2.0],
        }
    else:
        grid = {
            "n_estimators": [200, 350],
            "max_depth": [4, 6],
            "learning_rate": [0.05, 0.1],
            "min_child_weight": [5, 20],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
            "reg_lambda": [2.0, 5.0],
        }

    # Keep grid compact for reproducible, affordable runtime on laptop hardware.
    candidates = list(ParameterGrid(grid))[: (2 if quick else 8)]
    trials: list[dict[str, Any]] = []
    best_score = -1.0
    best_model: XGBClassifier | None = None
    best_params: dict[str, Any] = {}

    for params in candidates:
        model = XGBClassifier(
            **params,
            scale_pos_weight=spw,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
        )
        model.fit(X_train, y_train, verbose=False)
        val_prob = model.predict_proba(X_val)[:, 1]
        pr_auc = float(average_precision_score(y_val, val_prob)) if len(np.unique(y_val)) == 2 else 0.0
        trials.append({"params": params, "val_pr_auc": round(pr_auc, 6)})
        logger.info("XGB tune trial %s -> val PR-AUC=%.6f", params, pr_auc)
        if pr_auc > best_score:
            best_score = pr_auc
            best_model = model
            best_params = params

    assert best_model is not None
    return best_model, best_params, trials
