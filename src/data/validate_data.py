"""Comprehensive data validation and data quality reporting for PaySim."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import (
    PAYSIM_EXPECTED_COLUMNS,
    PAYSIM_TARGET_COLUMN,
    VALID_TRANSACTION_TYPES,
)

logger = logging.getLogger(__name__)


@dataclass
class ValidationIssue:
    """Structured representation of a single data quality check outcome."""

    check: str
    severity: str  # "info", "warning", "error"
    count: int
    message: str


@dataclass
class DataQualityReport:
    """Serializable summary of dataset structure, anomalies, and class balance."""

    row_count: int
    column_count: int
    memory_mb: float
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    duplicate_rows: int
    invalid_transaction_types: int
    negative_value_counts: dict[str, int]
    non_finite_counts: dict[str, int]
    step_range: dict[str, int]
    class_distribution: dict[str, int]
    fraud_rate: float
    type_distribution: dict[str, int]
    fraud_by_type: dict[str, dict[str, Any]]
    flagged_vs_fraud: dict[str, int]
    account_prefixes: dict[str, dict[str, int]]
    numeric_summary: dict[str, dict[str, float]]
    outlier_summary_iqr: dict[str, dict[str, Any]]
    issues: list[ValidationIssue] = field(default_factory=list)
    passed_critical_checks: bool = True

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload

    def save_json(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved data quality report to %s", output_path)
        return output_path


def _iqr_outlier_stats(series: pd.Series) -> dict[str, Any]:
    clean = series.dropna().astype(float)
    if clean.empty:
        return {"q1": 0.0, "q3": 0.0, "iqr": 0.0, "lower": 0.0, "upper": 0.0, "outlier_count": 0, "outlier_pct": 0.0}
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = int(((clean < lower) | (clean > upper)).sum())
    return {
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower": round(lower, 4),
        "upper": round(upper, 4),
        "outlier_count": outliers,
        "outlier_pct": round(100.0 * outliers / len(clean), 4),
    }


def _prefix_counts(series: pd.Series) -> dict[str, int]:
    prefixes = series.astype(str).str[0].value_counts(dropna=False).to_dict()
    return {str(k): int(v) for k, v in prefixes.items()}


def validate_paysim_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
) -> DataQualityReport:
    """Run structural, statistical, and leakage-investigation checks on PaySim data.

    Never silently drops suspicious records; instead reports counts and severity.
    """
    issues: list[ValidationIssue] = []
    passed_critical = True

    expected = PAYSIM_EXPECTED_COLUMNS if require_target else tuple(
        c for c in PAYSIM_EXPECTED_COLUMNS if c not in ("isFraud", "isFlaggedFraud")
    )
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        passed_critical = False
        issues.append(
            ValidationIssue(
                check="schema_columns",
                severity="error",
                count=len(missing_cols),
                message=f"Missing required columns: {missing_cols}",
            )
        )

    if len(df) == 0:
        passed_critical = False
        issues.append(
            ValidationIssue(
                check="non_empty_dataset",
                severity="error",
                count=0,
                message="Dataset contains zero rows.",
            )
        )

    missing_values = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = sum(missing_values.values())
    if total_missing > 0:
        issues.append(
            ValidationIssue(
                check="missing_values",
                severity="warning",
                count=total_missing,
                message=f"Detected {total_missing:,} missing values across columns.",
            )
        )

    duplicate_rows = int(df.duplicated().sum()) if len(df) > 0 else 0
    if duplicate_rows > 0:
        issues.append(
            ValidationIssue(
                check="duplicate_rows",
                severity="warning",
                count=duplicate_rows,
                message=f"Detected {duplicate_rows:,} exact duplicate rows (not silently dropped).",
            )
        )

    # Transaction type domain check
    invalid_types = 0
    type_distribution: dict[str, int] = {}
    if "type" in df.columns:
        type_str = df["type"].astype(str)
        invalid_mask = ~type_str.isin(VALID_TRANSACTION_TYPES)
        invalid_types = int(invalid_mask.sum())
        type_distribution = {str(k): int(v) for k, v in type_str.value_counts().items()}
        if invalid_types > 0:
            passed_critical = False
            issues.append(
                ValidationIssue(
                    check="valid_transaction_types",
                    severity="error",
                    count=invalid_types,
                    message=f"Found {invalid_types:,} rows with unknown transaction type.",
                )
            )

    # Numeric integrity checks
    numeric_cols = [
        c for c in ("step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")
        if c in df.columns
    ]
    negative_value_counts: dict[str, int] = {}
    non_finite_counts: dict[str, int] = {}
    numeric_summary: dict[str, dict[str, float]] = {}
    outlier_summary: dict[str, dict[str, Any]] = {}

    for col in numeric_cols:
        arr = pd.to_numeric(df[col], errors="coerce")
        neg_count = int((arr < 0).sum())
        non_fin = int((~np.isfinite(arr.to_numpy(dtype=float, na_value=np.nan))).sum())
        negative_value_counts[col] = neg_count
        non_finite_counts[col] = non_fin
        if neg_count > 0:
            issues.append(
                ValidationIssue(
                    check=f"negative_{col}",
                    severity="warning",
                    count=neg_count,
                    message=f"Column '{col}' has {neg_count:,} negative values.",
                )
            )
        if non_fin > 0:
            issues.append(
                ValidationIssue(
                    check=f"non_finite_{col}",
                    severity="error",
                    count=non_fin,
                    message=f"Column '{col}' has {non_fin:,} non-finite or non-numeric values.",
                )
            )
            passed_critical = False

        desc = arr.dropna()
        if not desc.empty:
            numeric_summary[col] = {
                "mean": round(float(desc.mean()), 4),
                "std": round(float(desc.std(ddof=1)) if len(desc) > 1 else 0.0, 4),
                "min": round(float(desc.min()), 4),
                "p25": round(float(desc.quantile(0.25)), 4),
                "median": round(float(desc.median()), 4),
                "p75": round(float(desc.quantile(0.75)), 4),
                "p99": round(float(desc.quantile(0.99)), 4),
                "max": round(float(desc.max()), 4),
            }
            outlier_summary[col] = _iqr_outlier_stats(desc)

    step_range = {"min": 0, "max": 0}
    if "step" in df.columns and len(df) > 0:
        step_range = {"min": int(df["step"].min()), "max": int(df["step"].max())}

    # Target & leakage inspection
    class_distribution: dict[str, int] = {}
    fraud_rate = 0.0
    fraud_by_type: dict[str, dict[str, Any]] = {}
    flagged_vs_fraud: dict[str, int] = {}

    if PAYSIM_TARGET_COLUMN in df.columns and len(df) > 0:
        y = df[PAYSIM_TARGET_COLUMN]
        invalid_targets = int((~y.isin([0, 1])).sum())
        if invalid_targets > 0:
            passed_critical = False
            issues.append(
                ValidationIssue(
                    check="target_binary_values",
                    severity="error",
                    count=invalid_targets,
                    message=f"Target column '{PAYSIM_TARGET_COLUMN}' has non-binary values.",
                )
            )
        vc = y.value_counts().sort_index()
        class_distribution = {str(int(k)): int(v) for k, v in vc.items()}
        fraud_count = class_distribution.get("1", 0)
        fraud_rate = float(fraud_count / len(df))

        if "type" in df.columns:
            grouped = (
                df.assign(_type=df["type"].astype(str))
                .groupby("_type", observed=True)[PAYSIM_TARGET_COLUMN]
                .agg(total="count", fraud_count="sum")
            )
            for tx_type, row in grouped.iterrows():
                total = int(row["total"])
                fc = int(row["fraud_count"])
                fraud_by_type[str(tx_type)] = {
                    "total": total,
                    "fraud_count": fc,
                    "fraud_rate_pct": round(100.0 * fc / total, 4) if total else 0.0,
                }

        if "isFlaggedFraud" in df.columns:
            flagged = df["isFlaggedFraud"]
            tp = int(((flagged == 1) & (y == 1)).sum())
            fp = int(((flagged == 1) & (y == 0)).sum())
            fn = int(((flagged == 0) & (y == 1)).sum())
            tn = int(((flagged == 0) & (y == 0)).sum())
            flagged_vs_fraud = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
            issues.append(
                ValidationIssue(
                    check="leakage_isFlaggedFraud",
                    severity="info",
                    count=tp + fp,
                    message=(
                        "isFlaggedFraud is an existing rule outcome (TP="
                        f"{tp}, FP={fp}, FN={fn}) and is excluded from model inputs to avoid leakage."
                    ),
                )
            )

    # Check account ID prefixes (Customer 'C' vs Merchant 'M')
    account_prefixes: dict[str, dict[str, int]] = {}
    for col in ("nameOrig", "nameDest"):
        if col in df.columns and len(df) > 0:
            account_prefixes[col] = _prefix_counts(df[col])

    # Domain observation: Merchant destination accounts ('M') lack balance info in PaySim
    if "nameDest" in df.columns and "oldbalanceDest" in df.columns and len(df) > 0:
        is_merchant = df["nameDest"].astype(str).str.startswith("M")
        merchant_count = int(is_merchant.sum())
        if merchant_count > 0:
            merchant_zero_bal = int(
                (is_merchant & (df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0)).sum()
            )
            issues.append(
                ValidationIssue(
                    check="merchant_zero_balance_pattern",
                    severity="info",
                    count=merchant_zero_bal,
                    message=(
                        f"{merchant_zero_bal:,}/{merchant_count:,} merchant ('M') destination "
                        "transactions have zero recorded old/new destination balance."
                    ),
                )
            )

    report = DataQualityReport(
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        memory_mb=round(float(df.memory_usage(deep=True).sum() / (1024 * 1024)), 2),
        columns=list(df.columns),
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        missing_values=missing_values,
        duplicate_rows=duplicate_rows,
        invalid_transaction_types=invalid_types,
        negative_value_counts=negative_value_counts,
        non_finite_counts=non_finite_counts,
        step_range=step_range,
        class_distribution=class_distribution,
        fraud_rate=round(fraud_rate, 6),
        type_distribution=type_distribution,
        fraud_by_type=fraud_by_type,
        flagged_vs_fraud=flagged_vs_fraud,
        account_prefixes=account_prefixes,
        numeric_summary=numeric_summary,
        outlier_summary_iqr=outlier_summary,
        issues=issues,
        passed_critical_checks=passed_critical,
    )
    return report


def validate_inference_dataframe(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Validate an uploaded batch CSV before running model inference."""
    required = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    errors: list[str] = []
    missing = [col for col in required if col not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return False, errors

    if len(df) == 0:
        errors.append("CSV file contains zero rows.")
        return False, errors

    bad_types = sorted(set(df["type"].astype(str)) - set(VALID_TRANSACTION_TYPES))
    if bad_types:
        errors.append(
            f"Unsupported transaction types: {bad_types}. Allowed: {list(VALID_TRANSACTION_TYPES)}"
        )

    for col in ("step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.isna().any():
            errors.append(f"Column '{col}' contains non-numeric or missing values.")
        elif (coerced < 0).any():
            errors.append(f"Column '{col}' contains negative values.")

    return len(errors) == 0, errors
