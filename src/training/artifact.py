"""Versioned model artifact persistence, schema validation, and safe loading."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

logger = logging.getLogger(__name__)

ARTIFACT_SCHEMA_VERSION = "1.0.0"

REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "artifact_schema_version",
    "model_version",
    "model_name",
    "estimator",
    "preprocessor",
    "feature_names",
    "threshold",
    "expected_input_schema",
    "training_metadata",
    "evaluation_metrics",
    "global_feature_importance",
)


class ArtifactValidationError(RuntimeError):
    """Raised when a saved model artifact is missing, corrupted, or incompatible."""


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 digest of a file for integrity verification."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_bundle(
    *,
    estimator: Any,
    preprocessor: Any,
    feature_names: list[str],
    threshold: float,
    model_name: str,
    model_version: str,
    training_metadata: dict[str, Any],
    evaluation_metrics: dict[str, Any],
    global_feature_importance: list[dict[str, Any]],
    shap_summary: Optional[list[dict[str, Any]]] = None,
    drift_reference_stats: Optional[dict[str, dict[str, float]]] = None,
    background_sample: Optional[np.ndarray] = None,
    artifact_path: Path,
    metadata_path: Path,
) -> dict[str, Any]:
    """Persist complete inference pipeline bundle + JSON metadata sidecar."""
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    created_at = datetime.now(timezone.utc).isoformat()
    feature_mode = str(training_metadata.get("feature_mode", "post_settlement_log"))
    required_fields = {
        "step": "int >= 1",
        "type": "PAYMENT | TRANSFER | CASH_OUT | DEBIT | CASH_IN",
        "amount": "float >= 0",
        "oldbalanceOrg": "float >= 0",
        "oldbalanceDest": "float >= 0",
    }
    if feature_mode == "post_settlement_log":
        required_fields["newbalanceOrig"] = "float >= 0"
        required_fields["newbalanceDest"] = "float >= 0"

    expected_input_schema = {
        "feature_mode": feature_mode,
        "required_fields": required_fields,
        "optional_fields": {
            "nameOrig": "string (account identifier, not used numerically)",
            "nameDest": "string (only 'M' merchant prefix used)",
        },
        "excluded_leakage_fields": (
            ["isFlaggedFraud", "isFraud", "newbalanceOrig", "newbalanceDest"]
            if feature_mode == "pre_transaction"
            else ["isFlaggedFraud", "isFraud"]
        ),
    }

    bundle: dict[str, Any] = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_version": model_version,
        "model_name": model_name,
        "created_at": created_at,
        "estimator": estimator,
        "preprocessor": preprocessor,
        "feature_names": list(feature_names),
        "threshold": float(threshold),
        "expected_input_schema": expected_input_schema,
        "training_metadata": training_metadata,
        "evaluation_metrics": evaluation_metrics,
        "global_feature_importance": global_feature_importance,
        "shap_summary": shap_summary or [],
        "drift_reference_stats": drift_reference_stats or {},
        "background_sample": background_sample,
    }

    tmp_path = artifact_path.with_suffix(".tmp")
    joblib.dump(bundle, tmp_path, compress=3)
    tmp_path.replace(artifact_path)

    sha256_hash = compute_file_sha256(artifact_path)
    sidecar = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_file": artifact_path.name,
        "artifact_sha256": sha256_hash,
        "model_version": model_version,
        "model_name": model_name,
        "created_at": created_at,
        "threshold": float(threshold),
        "feature_names": list(feature_names),
        "expected_input_schema": expected_input_schema,
        "training_metadata": training_metadata,
        "evaluation_metrics": evaluation_metrics,
        "global_feature_importance": global_feature_importance,
        "shap_summary": shap_summary or [],
        "drift_reference_stats": drift_reference_stats or {},
    }
    metadata_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    logger.info("Saved model bundle %s (v%s, sha256=%s...)", artifact_path, model_version, sha256_hash[:12])
    return sidecar


def validate_model_bundle(bundle: Any) -> dict[str, Any]:
    """Validate structure and required components of a loaded artifact bundle."""
    if not isinstance(bundle, dict):
        raise ArtifactValidationError("Loaded artifact is not a dictionary bundle.")

    missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
    if missing:
        raise ArtifactValidationError(f"Model bundle missing required keys: {missing}")

    if not hasattr(bundle["estimator"], "predict_proba"):
        raise ArtifactValidationError("Bundle estimator does not implement predict_proba().")

    if not hasattr(bundle["preprocessor"], "transform"):
        raise ArtifactValidationError("Bundle preprocessor does not implement transform().")

    threshold = float(bundle["threshold"])
    if not (0.0 < threshold < 1.0):
        raise ArtifactValidationError(f"Bundle threshold out of valid (0, 1) range: {threshold}")

    if not bundle["feature_names"]:
        raise ArtifactValidationError("Bundle feature_names list is empty.")

    return bundle


def load_model_bundle(
    artifact_path: Path,
    metadata_path: Optional[Path] = None,
    verify_checksum: bool = True,
) -> dict[str, Any]:
    """Safely load and validate a trusted local model artifact bundle."""
    if not artifact_path.is_file():
        raise ArtifactValidationError(
            f"Model artifact not found at {artifact_path}. "
            "Train a model first using: python scripts/train_model.py"
        )

    if verify_checksum and metadata_path is not None and metadata_path.is_file():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_hash = meta.get("artifact_sha256")
        if expected_hash:
            actual_hash = compute_file_sha256(artifact_path)
            if actual_hash != expected_hash:
                raise ArtifactValidationError(
                    "Artifact SHA-256 mismatch! Refusing to load potentially corrupted or modified file."
                )

    bundle = joblib.load(artifact_path)
    return validate_model_bundle(bundle)
