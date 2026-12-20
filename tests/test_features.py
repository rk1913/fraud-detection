"""Tests for feature engineering, preprocessing consistency, and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import (
    POST_SETTLEMENT_ONLY_FEATURES,
    PRE_TRANSACTION_NUMERIC_FEATURES,
    engineer_transaction_features,
)
from src.features.preprocessing import (
    build_feature_preprocessor,
    chronological_train_val_test_split,
    get_transformed_feature_names,
)


def test_pre_transaction_mode_excludes_all_post_tx_features() -> None:
    df_no_post_cols = pd.DataFrame(
        [
            {
                "step": 10,
                "type": "TRANSFER",
                "amount": 1500.0,
                "oldbalanceOrg": 1000.0,
                "oldbalanceDest": 200.0,
                "nameDest": "C999",
            }
        ]
    )
    feats = engineer_transaction_features(df_no_post_cols, feature_mode="pre_transaction")
    for post_col in POST_SETTLEMENT_ONLY_FEATURES:
        assert post_col not in feats.columns
    for pre_col in PRE_TRANSACTION_NUMERIC_FEATURES:
        assert pre_col in feats.columns
    assert feats.loc[0, "amount_exceeds_old_balance_org"] == 1.0
    assert feats.loc[0, "dest_is_merchant"] == 0.0

    prep_pre = build_feature_preprocessor(scale_numeric=False, feature_mode="pre_transaction")
    X_pre = prep_pre.fit_transform(df_no_post_cols)
    names_pre = get_transformed_feature_names(prep_pre)
    assert X_pre.shape == (1, len(PRE_TRANSACTION_NUMERIC_FEATURES) + 5)
    for post_col in POST_SETTLEMENT_ONLY_FEATURES:
        assert post_col not in names_pre

    with pytest.raises(ValueError):
        engineer_transaction_features(df_no_post_cols, feature_mode="invalid_mode")  # type: ignore[arg-type]


def test_feature_engineering_balance_deltas_and_zero_safety() -> None:
    df = pd.DataFrame(
        [
            {
                "step": 25,
                "type": "TRANSFER",
                "amount": 1000.0,
                "nameOrig": "C111",
                "oldbalanceOrg": 0.0,
                "newbalanceOrig": 0.0,
                "nameDest": "C222",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "isFlaggedFraud": 1,
                "isFraud": 1,
            },
            {
                "step": 12,
                "type": "PAYMENT",
                "amount": 250.0,
                "nameOrig": "C333",
                "oldbalanceOrg": 1000.0,
                "newbalanceOrig": 750.0,
                "nameDest": "M444",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            },
        ]
    )
    feats = engineer_transaction_features(df)

    # Leakage / raw ID / monotonically increasing step exclusion
    assert "isFlaggedFraud" not in feats.columns
    assert "isFraud" not in feats.columns
    assert "nameOrig" not in feats.columns
    assert "nameDest" not in feats.columns
    assert "step" not in feats.columns

    # Exact domain calculations
    assert feats.loc[0, "org_balance_was_zero"] == 1.0
    assert feats.loc[0, "dest_both_zero"] == 1.0
    assert feats.loc[0, "dest_is_merchant"] == 0.0
    assert feats.loc[0, "hour_of_day"] == 1.0

    assert feats.loc[1, "sender_balance_change"] == 250.0
    assert feats.loc[1, "sender_balance_error"] == 0.0
    assert feats.loc[1, "dest_is_merchant"] == 1.0
    assert feats.loc[1, "hour_of_day"] == 12.0

    numeric_only = feats.drop(columns=["type"]).to_numpy(dtype=float)
    assert np.all(np.isfinite(numeric_only))


def test_chronological_split_prevents_future_leakage(test_only_fixture_df: pd.DataFrame) -> None:
    split = chronological_train_val_test_split(test_only_fixture_df, train_frac=0.70, val_frac=0.15)
    assert split.X_train["step"].max() < split.X_val["step"].min()
    assert split.X_val["step"].max() < split.X_test["step"].min()
    assert "isFlaggedFraud" not in split.X_train.columns
    assert "isFraud" not in split.X_train.columns
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == len(test_only_fixture_df)


def test_preprocessor_training_and_inference_consistency(test_only_fixture_df: pd.DataFrame) -> None:
    split = chronological_train_val_test_split(test_only_fixture_df)
    prep = build_feature_preprocessor(scale_numeric=True)
    X_tr = prep.fit_transform(split.X_train)
    X_te = prep.transform(split.X_test)
    feature_names = get_transformed_feature_names(prep)

    assert X_tr.shape[1] == X_te.shape[1] == len(feature_names)
    assert np.all(np.isfinite(X_tr))
    assert np.all(np.isfinite(X_te))
    # Minimal API payload (without nameOrig/nameDest) must transform identically in width
    minimal = split.X_test.drop(columns=["nameOrig", "nameDest"]).head(3)
    X_min = prep.transform(minimal)
    assert X_min.shape == (3, len(feature_names))
