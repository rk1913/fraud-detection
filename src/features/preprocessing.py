"""Reproducible preprocessing and chronological splitting utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import PAYSIM_TARGET_COLUMN, VALID_TRANSACTION_TYPES
from src.features.feature_engineering import (
    TYPE_FEATURE_COLUMN,
    FeatureMode,
    PaySimFeatureEngineer,
    get_numeric_features,
    validate_feature_mode,
)

logger = logging.getLogger(__name__)


@dataclass
class ChronologicalSplit:
    """Container for time-ordered train/validation/test partitions."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    metadata: dict[str, object]


def chronological_train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    step_col: str = "step",
    target_col: str = PAYSIM_TARGET_COLUMN,
) -> ChronologicalSplit:
    """Split PaySim strictly by time step to avoid future-to-past data leakage.

    Rows sharing the same `step` are kept together in the same split boundary
    so no single simulated hour straddles train/val or val/test.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    ordered = df.sort_values(step_col, kind="mergesort").reset_index(drop=True)
    steps = ordered[step_col].to_numpy()
    n = len(ordered)

    raw_train_end = int(n * train_frac)
    raw_val_end = int(n * (train_frac + val_frac))

    # Snap split boundaries to step transitions so identical hours stay together.
    train_cutoff_step = int(steps[max(raw_train_end - 1, 0)])
    val_cutoff_step = int(steps[max(raw_val_end - 1, 0)])

    train_mask = steps <= train_cutoff_step
    val_mask = (steps > train_cutoff_step) & (steps <= val_cutoff_step)
    test_mask = steps > val_cutoff_step

    if not (train_mask.any() and val_mask.any() and test_mask.any()):
        # Fallback to strict index split only if step values are too coarse (e.g., tiny test fixtures)
        logger.warning(
            "Step-boundary split produced an empty partition (unique steps=%d); "
            "falling back to ordered index split which may split rows sharing a step.",
            int(np.unique(steps).size),
        )
        train_mask = np.zeros(n, dtype=bool)
        val_mask = np.zeros(n, dtype=bool)
        test_mask = np.zeros(n, dtype=bool)
        train_mask[:raw_train_end] = True
        val_mask[raw_train_end:raw_val_end] = True
        test_mask[raw_val_end:] = True
        split_mode = "ordered_index_fallback"
    else:
        split_mode = "step_boundary_chronological"

    feature_cols = [c for c in ordered.columns if c not in (target_col, "isFlaggedFraud")]

    train_df = ordered.loc[train_mask]
    val_df = ordered.loc[val_mask]
    test_df = ordered.loc[test_mask]

    y_train = train_df[target_col].to_numpy(dtype=np.int8)
    y_val = val_df[target_col].to_numpy(dtype=np.int8)
    y_test = test_df[target_col].to_numpy(dtype=np.int8)

    metadata: dict[str, object] = {
        "strategy": split_mode,
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": round(1.0 - train_frac - val_frac, 6),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_fraud": int(y_train.sum()),
        "val_fraud": int(y_val.sum()),
        "test_fraud": int(y_test.sum()),
        "train_fraud_rate": round(float(y_train.mean()), 6) if len(y_train) else 0.0,
        "val_fraud_rate": round(float(y_val.mean()), 6) if len(y_val) else 0.0,
        "test_fraud_rate": round(float(y_test.mean()), 6) if len(y_test) else 0.0,
        "train_step_range": [int(train_df[step_col].min()), int(train_df[step_col].max())] if len(train_df) else [],
        "val_step_range": [int(val_df[step_col].min()), int(val_df[step_col].max())] if len(val_df) else [],
        "test_step_range": [int(test_df[step_col].min()), int(test_df[step_col].max())] if len(test_df) else [],
        "note": (
            "Chronological split keeps earlier hours strictly in training and later hours "
            "in validation/test. Preprocessing and resampling are fit on training data only."
        ),
    }

    logger.info(
        "Chronological split (%s): train=%s (%d fraud), val=%s (%d fraud), test=%s (%d fraud)",
        split_mode,
        f"{len(train_df):,}",
        int(y_train.sum()),
        f"{len(val_df):,}",
        int(y_val.sum()),
        f"{len(test_df):,}",
        int(y_test.sum()),
    )

    return ChronologicalSplit(
        X_train=train_df[feature_cols].reset_index(drop=True),
        y_train=y_train,
        X_val=val_df[feature_cols].reset_index(drop=True),
        y_val=y_val,
        X_test=test_df[feature_cols].reset_index(drop=True),
        y_test=y_test,
        metadata=metadata,
    )


def build_feature_preprocessor(
    scale_numeric: bool = True,
    feature_mode: FeatureMode = "post_settlement_log",
) -> Pipeline:
    """Build a reproducible feature engineering + column preprocessing pipeline.

    Args:
        scale_numeric: Apply RobustScaler to numeric features (recommended for linear
            models like Logistic Regression; optional for tree-based models).
        feature_mode: ``"pre_transaction"`` (strictly pre-authorization inputs) or
            ``"post_settlement_log"`` (includes post-transaction balance fields).
    """
    mode = validate_feature_mode(feature_mode)
    numeric_features = list(get_numeric_features(mode))

    numeric_steps: list[Tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", RobustScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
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

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, [TYPE_FEATURE_COLUMN]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", PaySimFeatureEngineer(feature_mode=mode)),
            ("column_transform", column_transformer),
        ]
    )


def get_transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    """Return ordered output feature names after fitting a preprocessor pipeline."""
    column_transformer: ColumnTransformer = preprocessor.named_steps["column_transform"]
    return [str(name) for name in column_transformer.get_feature_names_out()]
