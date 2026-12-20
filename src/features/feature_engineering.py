"""Domain-driven feature engineering with explicit pre-transaction vs post-settlement modes.

Two strictly separated feature modes are supported:
- ``pre_transaction``:
    Uses ONLY information available before transaction authorization. Excludes
    ``newbalanceOrig``, ``newbalanceDest``, and every derived post-transaction feature.
- ``post_settlement_log``:
    Uses eligible PaySim transaction log fields including post-transaction balances
    (``newbalanceOrig``, ``newbalanceDest``) and balance-inconsistency features.
    Intended ONLY for post-settlement / forensic research comparisons; reflects
    simulator-specific artifacts that are unavailable pre-authorization.

Shared leakage controls across BOTH modes:
- Excludes ``isFlaggedFraud`` (existing rule outcome / target leakage).
- Never encodes raw account ID strings (``nameOrig``, ``nameDest``) numerically;
  only extracts the semantic merchant flag (``dest_is_merchant``).
- Excludes monotonically increasing raw ``step`` / day index so chronological splits
  cannot learn spurious future-time cutoffs; uses cyclical hour-of-day encodings.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import PAYSIM_EXCLUDED_LEAKAGE_COLUMNS, VALID_TRANSACTION_TYPES

FeatureMode = Literal["pre_transaction", "post_settlement_log"]
VALID_FEATURE_MODES: tuple[FeatureMode, ...] = ("pre_transaction", "post_settlement_log")

EPS: float = 1e-6
MAX_RATIO_CLIP: float = 1e6

# Strictly available BEFORE transaction authorization / settlement
PRE_TRANSACTION_NUMERIC_FEATURES: tuple[str, ...] = (
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "log_oldbalance_org",
    "log_oldbalance_dest",
    "amount_to_old_balance_org_ratio",
    "amount_to_old_balance_dest_ratio",
    "org_balance_was_zero",
    "dest_balance_was_zero",
    "amount_equals_old_balance_org",
    "amount_exceeds_old_balance_org",
    "dest_is_merchant",
    "hour_of_day",
    "hour_sin",
    "hour_cos",
)

# Depend on post-transaction settled balances (newbalanceOrig / newbalanceDest)
POST_SETTLEMENT_ONLY_FEATURES: tuple[str, ...] = (
    "newbalanceOrig",
    "newbalanceDest",
    "sender_balance_change",
    "receiver_balance_change",
    "sender_balance_error",
    "receiver_balance_error",
    "abs_sender_balance_error",
    "abs_receiver_balance_error",
    "org_balance_became_zero",
    "org_drained_to_zero",
    "dest_both_zero",
)

POST_SETTLEMENT_NUMERIC_FEATURES: tuple[str, ...] = (
    *PRE_TRANSACTION_NUMERIC_FEATURES,
    *POST_SETTLEMENT_ONLY_FEATURES,
)

# Backward-compatible alias referring to full eligible log features
ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = POST_SETTLEMENT_NUMERIC_FEATURES

TYPE_FEATURE_COLUMN: str = "type"


def validate_feature_mode(feature_mode: str) -> FeatureMode:
    if feature_mode not in VALID_FEATURE_MODES:
        raise ValueError(
            f"Unsupported feature_mode '{feature_mode}'. Expected one of {VALID_FEATURE_MODES}."
        )
    return feature_mode  # type: ignore[return-value]


def get_numeric_features(feature_mode: FeatureMode = "post_settlement_log") -> tuple[str, ...]:
    """Return ordered numeric feature names permitted for the given feature mode."""
    mode = validate_feature_mode(feature_mode)
    if mode == "pre_transaction":
        return PRE_TRANSACTION_NUMERIC_FEATURES
    return POST_SETTLEMENT_NUMERIC_FEATURES


def engineer_transaction_features(
    df: pd.DataFrame,
    feature_mode: FeatureMode = "post_settlement_log",
) -> pd.DataFrame:
    """Compute deterministic, leak-controlled transaction features for a given mode.

    In ``pre_transaction`` mode, ``newbalanceOrig`` and ``newbalanceDest`` are never
    accessed (and need not even be present in ``df``).
    """
    mode = validate_feature_mode(feature_mode)

    required_min = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]
    if mode == "post_settlement_log":
        required_min.extend(["newbalanceOrig", "newbalanceDest"])

    missing = [col for col in required_min if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns for feature_mode='{mode}': {missing}"
        )

    # Drop target and known leakage columns without mutating caller's DataFrame
    drop_cols = [c for c in (*PAYSIM_EXCLUDED_LEAKAGE_COLUMNS, "isFraud") if c in df.columns]
    work = df.drop(columns=drop_cols) if drop_cols else df

    step = pd.to_numeric(work["step"], errors="raise").to_numpy(dtype=np.float64)
    amount = np.maximum(pd.to_numeric(work["amount"], errors="raise").to_numpy(dtype=np.float64), 0.0)
    old_org = np.maximum(pd.to_numeric(work["oldbalanceOrg"], errors="raise").to_numpy(dtype=np.float64), 0.0)
    old_dest = np.maximum(pd.to_numeric(work["oldbalanceDest"], errors="raise").to_numpy(dtype=np.float64), 0.0)
    tx_type = work["type"].astype(str).to_numpy()

    # Safe pre-transaction ratio features
    amount_to_org_ratio = np.where(
        old_org > EPS,
        np.clip(amount / (old_org + EPS), 0.0, MAX_RATIO_CLIP),
        np.where(amount > 0, MAX_RATIO_CLIP, 0.0),
    )
    amount_to_dest_ratio = np.where(
        old_dest > EPS,
        np.clip(amount / (old_dest + EPS), 0.0, MAX_RATIO_CLIP),
        np.where(amount > 0, MAX_RATIO_CLIP, 0.0),
    )

    # Pre-transaction zero-balance & requested-amount indicators
    org_was_zero = (old_org <= EPS).astype(np.float64)
    dest_was_zero = (old_dest <= EPS).astype(np.float64)
    amount_eq_old_org = ((old_org > EPS) & (np.abs(amount - old_org) <= 1e-2)).astype(np.float64)
    amount_gt_old_org = (amount > (old_org + 1e-2)).astype(np.float64)

    # Merchant destination indicator from nameDest if available, else inferred from PAYMENT
    if "nameDest" in work.columns:
        name_dest_series = work["nameDest"].fillna("").astype(str)
        has_prefix = name_dest_series.str.len() > 0
        dest_is_merchant = np.where(
            has_prefix.to_numpy(),
            name_dest_series.str.startswith("M").to_numpy(dtype=np.float64),
            (tx_type == "PAYMENT").astype(np.float64),
        )
    else:
        dest_is_merchant = (tx_type == "PAYMENT").astype(np.float64)

    # Cyclical hour-of-day timing features (PaySim step = 1 hour)
    hour = np.mod(step, 24.0)
    hour_rad = 2.0 * np.pi * hour / 24.0
    hour_sin = np.sin(hour_rad)
    hour_cos = np.cos(hour_rad)

    feature_dict: dict[str, object] = {
        "type": pd.Categorical(tx_type, categories=list(VALID_TRANSACTION_TYPES)),
        "amount": amount,
        "log_amount": np.log1p(amount),
        "oldbalanceOrg": old_org,
        "oldbalanceDest": old_dest,
        "log_oldbalance_org": np.log1p(old_org),
        "log_oldbalance_dest": np.log1p(old_dest),
        "amount_to_old_balance_org_ratio": amount_to_org_ratio,
        "amount_to_old_balance_dest_ratio": amount_to_dest_ratio,
        "org_balance_was_zero": org_was_zero,
        "dest_balance_was_zero": dest_was_zero,
        "amount_equals_old_balance_org": amount_eq_old_org,
        "amount_exceeds_old_balance_org": amount_gt_old_org,
        "dest_is_merchant": dest_is_merchant,
        "hour_of_day": hour,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
    }

    if mode == "post_settlement_log":
        new_org = np.maximum(pd.to_numeric(work["newbalanceOrig"], errors="raise").to_numpy(dtype=np.float64), 0.0)
        new_dest = np.maximum(pd.to_numeric(work["newbalanceDest"], errors="raise").to_numpy(dtype=np.float64), 0.0)

        sender_change = old_org - new_org
        receiver_change = new_dest - old_dest
        sender_error = new_org + amount - old_org
        receiver_error = old_dest + amount - new_dest

        feature_dict.update(
            {
                "newbalanceOrig": new_org,
                "newbalanceDest": new_dest,
                "sender_balance_change": sender_change,
                "receiver_balance_change": receiver_change,
                "sender_balance_error": sender_error,
                "receiver_balance_error": receiver_error,
                "abs_sender_balance_error": np.abs(sender_error),
                "abs_receiver_balance_error": np.abs(receiver_error),
                "org_balance_became_zero": (new_org <= EPS).astype(np.float64),
                "org_drained_to_zero": ((old_org > EPS) & (new_org <= EPS)).astype(np.float64),
                "dest_both_zero": ((old_dest <= EPS) & (new_dest <= EPS)).astype(np.float64),
            }
        )

    return pd.DataFrame(feature_dict, index=df.index)


class PaySimFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapping mode-aware PaySim feature engineering."""

    def __init__(self, feature_mode: FeatureMode = "post_settlement_log") -> None:
        self.feature_mode: FeatureMode = validate_feature_mode(feature_mode)

    def fit(self, X: pd.DataFrame, y: object = None) -> "PaySimFeatureEngineer":
        validate_feature_mode(self.feature_mode)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_transaction_features(X, feature_mode=self.feature_mode)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array([TYPE_FEATURE_COLUMN, *get_numeric_features(self.feature_mode)], dtype=object)
