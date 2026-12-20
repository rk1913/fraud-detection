"""End-to-end FastAPI endpoint tests using TestClient and isolated SQLite DB."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.database import reset_db_engine
from api.main import create_app
from api.predictor import FraudPredictorService


@pytest.fixture()
def api_client(tmp_path: Path, trained_test_bundle_paths: dict[str, Path]):
    reset_db_engine()
    predictor = FraudPredictorService(
        artifact_path=trained_test_bundle_paths["artifact_path"],
        metadata_path=trained_test_bundle_paths["metadata_path"],
    )
    assert predictor.load() is True
    db_url = f"sqlite:///{tmp_path / 'api_test.db'}"
    app = create_app(predictor_service=predictor, database_url=db_url)
    with TestClient(app) as client:
        yield client
    reset_db_engine()


@pytest.fixture()
def unloaded_api_client(tmp_path: Path):
    reset_db_engine()
    missing_predictor = FraudPredictorService(
        artifact_path=tmp_path / "missing.joblib",
        metadata_path=tmp_path / "missing.json",
    )
    missing_predictor.load()
    db_url = f"sqlite:///{tmp_path / 'api_unloaded.db'}"
    app = create_app(predictor_service=missing_predictor, database_url=db_url)
    with TestClient(app) as client:
        yield client
    reset_db_engine()


def test_health_ok_and_degraded(api_client: TestClient, unloaded_api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["database_ok"] is True

    deg = unloaded_api_client.get("/health")
    assert deg.status_code == 200
    assert deg.json()["status"] == "degraded"
    assert deg.json()["model_loaded"] is False


def test_missing_model_returns_503_not_fake_prediction(unloaded_api_client: TestClient) -> None:
    payload = {
        "step": 10,
        "type": "TRANSFER",
        "amount": 1000.0,
        "oldbalanceOrg": 1000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    }
    resp = unloaded_api_client.post("/predict", json=payload)
    assert resp.status_code == 503
    assert unloaded_api_client.get("/model/info").status_code == 503
    assert unloaded_api_client.get("/metrics").status_code == 503


def test_single_predict_schema_and_persistence(api_client: TestClient) -> None:
    payload = {
        "transaction_id": "API-TX-001",
        "step": 20,
        "type": "TRANSFER",
        "amount": 50000.0,
        "oldbalanceOrg": 50000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "nameDest": "C999999",
    }
    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["transaction_id"] == "API-TX-001"
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["predicted_class"] in (0, 1)
    assert data["risk_category"] in ("LOW", "MEDIUM", "HIGH")
    assert data["explanation"] is not None
    assert len(data["explanation"]["top_features"]) > 0

    hist = api_client.get("/transactions?page=1&page_size=10")
    assert hist.status_code == 200
    hbody = hist.json()
    assert hbody["total"] == 1
    assert hbody["items"][0]["transaction_id"] == "API-TX-001"


def test_invalid_payload_returns_422(api_client: TestClient) -> None:
    bad_payload = {
        "step": 10,
        "type": "CRYPTO_WIRE",
        "amount": -50.0,
        "oldbalanceOrg": 100.0,
        "newbalanceOrig": 50.0,
    }
    resp = api_client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_batch_json_and_csv_endpoints(api_client: TestClient) -> None:
    rows = [
        {
            "step": 15,
            "type": "PAYMENT",
            "amount": 120.0,
            "oldbalanceOrg": 500.0,
            "newbalanceOrig": 380.0,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        },
        {
            "step": 16,
            "type": "CASH_OUT",
            "amount": 90000.0,
            "oldbalanceOrg": 90000.0,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 0.0,
        },
    ]
    batch_resp = api_client.post("/predict/batch", json={"transactions": rows})
    assert batch_resp.status_code == 200
    assert batch_resp.json()["count"] == 2

    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    csv_resp = api_client.post(
        "/predict/batch/csv",
        files={"file": ("sample.csv", buf.getvalue().encode("utf-8"), "text/csv")},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.json()["count"] == 2

    bad_ext = api_client.post(
        "/predict/batch/csv",
        files={"file": ("sample.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    bad_schema = api_client.post(
        "/predict/batch/csv",
        files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert bad_schema.status_code == 422


def test_model_info_metrics_and_monitoring(api_client: TestClient) -> None:
    info = api_client.get("/model/info")
    assert info.status_code == 200
    assert info.json()["model_version"] == "test-fixture-v1"

    metrics = api_client.get("/metrics")
    assert metrics.status_code == 200
    assert "test_metrics" in metrics.json()["evaluation_metrics"]

    mon = api_client.get("/monitoring/summary")
    assert mon.status_code == 200
    mbody = mon.json()
    assert "service" in mbody
    assert "input_drift" in mbody
    assert mbody["ground_truth_monitoring"]["status"] == "awaiting_delayed_labels"


def test_dashboard_api_client_batch_csv_timeout_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from dashboard.components.api_client import FraudApiClient

    captured: dict = {}

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {"count": 1, "flagged_count": 0, "predictions": []}

    def _fake_request(method, url, timeout=None, **kwargs):
        captured["method"] = method
        captured["url"] = url
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr("dashboard.components.api_client.requests.request", _fake_request)
    client = FraudApiClient(base_url="http://127.0.0.1:8000", timeout=30)
    res = client.predict_batch_csv("sample.csv", b"a,b\n1,2\n")
    assert res["count"] == 1
    assert captured["timeout"] == 90
