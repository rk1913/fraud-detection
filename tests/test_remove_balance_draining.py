"""Tests for REMOVE_BALANCE_DRAINING bundle, explicit model profile selection, and API warnings."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.database import reset_db_engine
from api.main import create_app
from api.predictor import FraudPredictorService
from src.config import PROJECT_ROOT, get_settings, override_env
from src.training.artifact import load_model_bundle

PRE_DIR = PROJECT_ROOT / "models" / "artifacts" / "pre_transaction"
RBD_DIR = PROJECT_ROOT / "models" / "artifacts" / "remove_balance_draining"


def _restore_env(monkeypatch: pytest.MonkeyPatch, key: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def test_real_bundles_load_and_pass_sha256_integrity() -> None:
    pre_bundle = load_model_bundle(
        PRE_DIR / "fraud_model_bundle.joblib",
        PRE_DIR / "model_metadata.json",
        verify_checksum=True,
    )
    rbd_bundle = load_model_bundle(
        RBD_DIR / "fraud_model_bundle.joblib",
        RBD_DIR / "model_metadata.json",
        verify_checksum=True,
    )
    assert pre_bundle["model_name"] == "logistic_regression_balanced"
    assert len(pre_bundle["feature_names"]) == 21

    assert rbd_bundle["model_name"] == "xgboost_weighted"
    assert len(rbd_bundle["feature_names"]) == 17
    assert rbd_bundle["threshold"] == 0.99
    assert rbd_bundle["training_metadata"]["feature_mode"] == "remove_balance_draining"

    # Match exact historical experiment feature schema
    hist_meta = json.loads(
        (
            PROJECT_ROOT
            / "models"
            / "artifacts"
            / "shortcut_ablation"
            / "remove_balance_draining"
            / "model_metadata.json"
        ).read_text(encoding="utf-8")
    )
    assert rbd_bundle["feature_names"] == hist_meta["included_transformed_features"]

    # Confirm all direct/indirect draining shortcut & post-tx features excluded
    for forbidden in (
        "amount_equals_old_balance_org",
        "amount_exceeds_old_balance_org",
        "org_balance_was_zero",
        "amount_to_old_balance_org_ratio",
        "newbalanceOrig",
        "newbalanceDest",
    ):
        assert forbidden not in rbd_bundle["feature_names"]


def test_remove_balance_draining_predictor_compatibility() -> None:
    service = FraudPredictorService(
        artifact_path=RBD_DIR / "fraud_model_bundle.joblib",
        metadata_path=RBD_DIR / "model_metadata.json",
    )
    assert service.load() is True
    assert service.model_name == "xgboost_weighted"
    assert service.feature_mode == "remove_balance_draining"
    assert "REMOVE_BALANCE_DRAINING" in service.model_warning
    assert "SYNTHETIC DATASET WARNING" in service.synthetic_dataset_warning

    # Works even without post-transaction columns present
    sample = pd.DataFrame(
        [
            {
                "step": 400,
                "type": "TRANSFER",
                "amount": 50000.0,
                "oldbalanceOrg": 50000.0,
                "oldbalanceDest": 0.0,
                "nameDest": "C123456",
            }
        ]
    )
    preds, latency_ms = service.predict_dataframe(sample, include_explanation=True)
    assert len(preds) == 1
    assert latency_ms >= 0.0
    p = preds[0]
    assert 0.0 <= p["fraud_probability"] <= 1.0
    assert p["predicted_class"] in (0, 1)
    assert p["feature_mode"] == "remove_balance_draining"
    assert p["explanation"] is not None
    assert len(p["explanation"]["top_features"]) > 0


def test_invalid_model_profile_fails_loudly_without_silent_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ACTIVE_MODEL_PROFILE", "nonexistent_profile")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError, match="Refusing to silently switch models"):
            get_settings().resolve_active_model_paths()

        service = FraudPredictorService()
        assert service.load() is False
        assert service.config_error is not None
        assert "nonexistent_profile" in service.config_error

        reset_db_engine()
        app = create_app(
            predictor_service=service,
            database_url=f"sqlite:///{tmp_path / 'bad_cfg.db'}",
        )
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            hb = health.json()
            assert hb["status"] == "degraded"
            assert hb["model_loaded"] is False
            assert hb["model_profile"] == "invalid"
            assert "nonexistent_profile" in hb["config_error"]
            assert client.get("/model/info").status_code == 503
            assert (
                client.post(
                    "/predict",
                    json={
                        "step": 400,
                        "type": "TRANSFER",
                        "amount": 100.0,
                        "oldbalanceOrg": 100.0,
                        "newbalanceOrig": 0.0,
                        "oldbalanceDest": 0.0,
                        "newbalanceDest": 0.0,
                    },
                ).status_code
                == 503
            )
        reset_db_engine()
    finally:
        _restore_env(monkeypatch, "ACTIVE_MODEL_PROFILE", None)


@pytest.mark.parametrize(
    ("profile", "expected_mode", "expected_model"),
    [
        ("pre_transaction", "pre_transaction", "logistic_regression_balanced"),
        ("remove_balance_draining", "remove_balance_draining", "xgboost_weighted"),
    ],
)
def test_api_selects_profile_and_returns_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    expected_mode: str,
    expected_model: str,
) -> None:
    monkeypatch.setenv("ACTIVE_MODEL_PROFILE", profile)
    get_settings.cache_clear()
    try:
        reset_db_engine()
        service = FraudPredictorService()
        assert service.load() is True
        app = create_app(
            predictor_service=service,
            database_url=f"sqlite:///{tmp_path / f'{profile}.db'}",
        )
        with TestClient(app) as client:
            health = client.get("/health").json()
            assert health["status"] == "ok"
            assert health["model_profile"] == profile
            assert health["feature_mode"] == expected_mode
            assert "SYNTHETIC DATASET WARNING" in health["synthetic_dataset_warning"]

            info = client.get("/model/info").json()
            assert info["model_name"] == expected_model
            assert info["model_profile"] == profile
            assert info["feature_mode"] == expected_mode
            assert expected_mode.upper() in info["model_warning"]
            assert "SYNTHETIC DATASET WARNING" in info["synthetic_dataset_warning"]

            metrics = client.get("/metrics").json()
            assert metrics["model_profile"] == profile
            assert metrics["feature_mode"] == expected_mode
            assert expected_mode.upper() in metrics["model_warning"]

            pred = client.post(
                "/predict",
                json={
                    "step": 400,
                    "type": "TRANSFER",
                    "amount": 50000.0,
                    "oldbalanceOrg": 50000.0,
                    "newbalanceOrig": 0.0,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 0.0,
                },
            ).json()
            assert pred["model_profile"] == profile
            assert pred["feature_mode"] == expected_mode
            assert expected_mode.upper() in pred["model_warning"]
            assert "SYNTHETIC DATASET WARNING" in pred["synthetic_dataset_warning"]
        reset_db_engine()
    finally:
        _restore_env(monkeypatch, "ACTIVE_MODEL_PROFILE", None)
