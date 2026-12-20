"""Centralized application configuration and project constants."""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SYNTHETIC_DATASET_WARNING: str = (
    "SYNTHETIC DATASET WARNING: Trained on PaySim, a synthetic mobile-money simulation. "
    "Reported metrics do NOT establish performance on real banking transactions."
)

MODEL_PROFILES: dict[str, dict[str, str]] = {
    "pre_transaction": {
        "artifact_path": "models/artifacts/pre_transaction/fraud_model_bundle.joblib",
        "metadata_path": "models/artifacts/pre_transaction/model_metadata.json",
        "feature_mode": "pre_transaction",
        "warning": (
            "MODEL MODE: PRE_TRANSACTION (21 features, baseline). Excludes post-transaction "
            "balances but still includes PaySim simulator shortcut features "
            "(`amount_equals_old_balance_org`, `amount_to_old_balance_org_ratio`), which "
            "inflate offline scores near 1.0000."
        ),
    },
    "remove_balance_draining": {
        "artifact_path": "models/artifacts/remove_balance_draining/fraud_model_bundle.joblib",
        "metadata_path": "models/artifacts/remove_balance_draining/model_metadata.json",
        "feature_mode": "remove_balance_draining",
        "warning": (
            "MODEL MODE: REMOVE_BALANCE_DRAINING (17 features, experimental xgboost_weighted). "
            "Excludes explicit and ratio full-balance-draining shortcuts plus post-transaction "
            "balances. Residual synthetic structure (deep trees approximating amount ~ oldbalanceOrg) "
            "may still inflate metrics relative to live banking data."
        ),
    },
    "post_settlement_log": {
        "artifact_path": "models/artifacts/post_settlement_log/fraud_model_bundle.joblib",
        "metadata_path": "models/artifacts/post_settlement_log/model_metadata.json",
        "feature_mode": "post_settlement_log",
        "warning": (
            "MODEL MODE: POST_SETTLEMENT_LOG (32 features, diagnostic only). Uses post-transaction "
            "settled balances (`newbalanceOrig`, `newbalanceDest`) unavailable before authorization. "
            "Do NOT use for pre-authorization scoring."
        ),
    },
}


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    # Explicit model profile selection (no silent fallback if invalid):
    # Options: "pre_transaction" | "remove_balance_draining" | "post_settlement_log"
    # When unset, MODEL_ARTIFACT_PATH and MODEL_METADATA_PATH are used directly.
    active_model_profile: Optional[str] = None

    # Paths (resolved relative to PROJECT_ROOT when not absolute)
    dataset_path: str = "data/raw/PS_20174392719_1491204439457_log.csv"
    model_artifact_path: str = "models/artifacts/pre_transaction/fraud_model_bundle.joblib"
    model_metadata_path: str = "models/artifacts/pre_transaction/model_metadata.json"
    reports_dir: str = "reports"
    figures_dir: str = "reports/figures"

    # Risk banding thresholds on predicted fraud probability
    risk_low_max: float = 0.30
    risk_medium_max: float = 0.70

    # Database
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'fraud_detection.db'}"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    max_batch_size: int = 10000
    max_upload_mb: int = 25
    rate_limit_requests_per_min: int = 120
    enable_shap_on_single_predict: bool = True

    # Dashboard
    api_base_url: str = "http://127.0.0.1:8000"

    # Reproducibility
    random_state: int = 42

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a possibly relative path against PROJECT_ROOT."""
        path = Path(raw_path).expanduser()
        if path.is_absolute():
            return path
        return (PROJECT_ROOT / path).resolve()

    @property
    def resolved_dataset_path(self) -> Path:
        return self.resolve_path(self.dataset_path)

    def resolve_active_model_paths(self) -> tuple[Path, Path, str]:
        """Resolve (artifact_path, metadata_path, profile_name) strictly with NO silent fallback."""
        raw_profile = (self.active_model_profile or "").strip()
        if raw_profile:
            key = raw_profile.lower()
            if key not in MODEL_PROFILES:
                raise ValueError(
                    f"Invalid ACTIVE_MODEL_PROFILE='{raw_profile}'. "
                    f"Allowed values: {sorted(MODEL_PROFILES.keys())}. Refusing to silently switch models."
                )
            spec = MODEL_PROFILES[key]
            return (
                self.resolve_path(spec["artifact_path"]),
                self.resolve_path(spec["metadata_path"]),
                key,
            )
        return (
            self.resolve_path(self.model_artifact_path),
            self.resolve_path(self.model_metadata_path),
            "custom_path",
        )

    @property
    def resolved_model_artifact_path(self) -> Path:
        return self.resolve_active_model_paths()[0]

    @property
    def resolved_model_metadata_path(self) -> Path:
        return self.resolve_active_model_paths()[1]

    @property
    def resolved_reports_dir(self) -> Path:
        return self.resolve_path(self.reports_dir)

    @property
    def resolved_figures_dir(self) -> Path:
        return self.resolve_path(self.figures_dir)

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["http://localhost:8501"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()


# PaySim Dataset Schema Constants
PAYSIM_EXPECTED_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

PAYSIM_INPUT_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
)

PAYSIM_TARGET_COLUMN: str = "isFraud"
PAYSIM_EXCLUDED_LEAKAGE_COLUMNS: tuple[str, ...] = ("isFlaggedFraud",)

VALID_TRANSACTION_TYPES: tuple[str, ...] = (
    "PAYMENT",
    "TRANSFER",
    "CASH_OUT",
    "DEBIT",
    "CASH_IN",
)

# Optimal memory dtypes when reading PaySim CSV
PAYSIM_DTYPES: dict[str, str] = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

# Environment override helper for tests
def override_env(key: str, value: str) -> None:
    os.environ[key] = value
    get_settings.cache_clear()
