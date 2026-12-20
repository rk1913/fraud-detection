"""Tests for PaySim data loading, schema enforcement, and quality reporting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.load_data import DatasetNotFoundError, DatasetSchemaError, load_paysim_data
from src.data.validate_data import validate_inference_dataframe, validate_paysim_dataframe


def test_missing_dataset_raises_actionable_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetNotFoundError) as exc:
        load_paysim_data(missing)
    assert "kaggle.com/datasets/ealaxi/paysim1" in str(exc.value)
    assert "PS_20174392719_1491204439457_log.csv" in str(exc.value)


def test_wrong_schema_csv_raises_error(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}).to_csv(bad_csv, index=False)
    with pytest.raises(DatasetSchemaError):
        load_paysim_data(bad_csv)


def test_load_and_validate_fixture_csv(test_only_fixture_csv: Path) -> None:
    df = load_paysim_data(test_only_fixture_csv)
    report = validate_paysim_dataframe(df, require_target=True)
    assert report.passed_critical_checks is True
    assert report.row_count == len(df)
    assert report.column_count == 11
    assert report.duplicate_rows == 0
    assert "isFlaggedFraud" in report.columns
    assert any(issue.check == "leakage_isFlaggedFraud" for issue in report.issues)


def test_validation_detects_duplicates_and_invalid_types(test_only_fixture_df: pd.DataFrame) -> None:
    dirty = pd.concat([test_only_fixture_df.head(5), test_only_fixture_df.head(1)], ignore_index=True)
    # Mutate non-duplicate rows so the duplicate copy of row 0 remains exact.
    dirty.loc[2, "type"] = "INVALID_TX"
    dirty.loc[3, "amount"] = -10.0

    report = validate_paysim_dataframe(dirty, require_target=True)
    assert report.passed_critical_checks is False
    assert report.duplicate_rows == 1
    assert report.invalid_transaction_types == 1
    assert report.negative_value_counts["amount"] == 1


def test_validate_inference_dataframe_checks() -> None:
    good = pd.DataFrame(
        [
            {
                "step": 10,
                "type": "TRANSFER",
                "amount": 500.0,
                "oldbalanceOrg": 1000.0,
                "newbalanceOrig": 500.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 500.0,
            }
        ]
    )
    ok, errors = validate_inference_dataframe(good)
    assert ok is True
    assert errors == []

    missing_col = good.drop(columns=["amount"])
    ok2, errors2 = validate_inference_dataframe(missing_col)
    assert ok2 is False
    assert any("amount" in e for e in errors2)
