"""Efficient, schema-aware loading utilities for the PaySim dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from src.config import (
    PAYSIM_DTYPES,
    PAYSIM_EXPECTED_COLUMNS,
    get_settings,
)

logger = logging.getLogger(__name__)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the configured PaySim CSV file is missing."""


class DatasetSchemaError(ValueError):
    """Raised when the loaded dataset does not match expected schema."""


def resolve_dataset_path(path: Optional[str | Path] = None) -> Path:
    """Resolve dataset path from argument or centralized settings."""
    if path is not None:
        return Path(path).expanduser().resolve()
    return get_settings().resolved_dataset_path


def dataset_exists(path: Optional[str | Path] = None) -> bool:
    """Return True if the dataset file exists and is non-empty."""
    target = resolve_dataset_path(path)
    return target.is_file() and target.stat().st_size > 0


def format_missing_dataset_message(path: Path) -> str:
    """Build clear, actionable instructions when PaySim CSV is unavailable."""
    return (
        f"PaySim dataset not found at: {path}\n"
        "Download instructions:\n"
        "  1. Visit https://www.kaggle.com/datasets/ealaxi/paysim1\n"
        "  2. Download and extract PS_20174392719_1491204439457_log.csv (~470 MB)\n"
        "  3. Place it at: data/raw/PS_20174392719_1491204439457_log.csv\n"
        "     OR set DATASET_PATH=/path/to/PS_20174392719_1491204439457_log.csv in .env\n"
        "  4. Alternatively, configure Kaggle CLI credentials and run: python scripts/download_data.py"
    )


def load_paysim_data(
    path: Optional[str | Path] = None,
    usecols: Optional[Iterable[str]] = None,
    nrows: Optional[int] = None,
    require_target: bool = True,
) -> pd.DataFrame:
    """Load the PaySim CSV using memory-conscious dtypes.

    Args:
        path: Optional explicit CSV path. Defaults to settings.DATASET_PATH.
        usecols: Optional subset of columns to read.
        nrows: Optional row limit for rapid smoke checks or EDA sampling.
        require_target: If True, enforce presence of `isFraud` column.

    Returns:
        DataFrame with PaySim schema and memory-efficient dtypes.
    """
    csv_path = resolve_dataset_path(path)
    if not csv_path.is_file():
        raise DatasetNotFoundError(format_missing_dataset_message(csv_path))

    # Inspect header first so we fail fast on wrong files before loading 6.3M rows.
    header_cols = list(pd.read_csv(csv_path, nrows=0).columns)
    required = list(PAYSIM_EXPECTED_COLUMNS) if require_target else [
        c for c in PAYSIM_EXPECTED_COLUMNS if c not in ("isFraud", "isFlaggedFraud")
    ]
    missing = [col for col in required if col not in header_cols]
    if missing:
        raise DatasetSchemaError(
            f"Missing required columns in {csv_path.name}: {missing}. "
            f"Found columns: {header_cols}"
        )

    selected_cols = list(usecols) if usecols is not None else header_cols
    dtype_map = {col: dtype for col, dtype in PAYSIM_DTYPES.items() if col in selected_cols}

    logger.info("Loading PaySim dataset from %s (nrows=%s)", csv_path, nrows)
    df = pd.read_csv(
        csv_path,
        usecols=selected_cols,
        nrows=nrows,
        dtype=dtype_map,
        low_memory=False,
    )
    logger.info(
        "Loaded %s rows x %s columns (memory: %.1f MB)",
        f"{len(df):,}",
        df.shape[1],
        df.memory_usage(deep=True).sum() / (1024 * 1024),
    )
    return df
