"""Tests for Phase 3.2 deployment preparation (secrets lookup, timeout, Postgres URL)."""

from __future__ import annotations

import sys
import types

import pytest

from api.database import normalize_database_url
from dashboard.components.api_client import FraudApiClient, get_api_base_url


def test_api_base_url_prefers_streamlit_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_st = types.SimpleNamespace(secrets={"API_BASE_URL": "https://api.example.com/"})
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setenv("API_BASE_URL", "https://env.example.com")
    assert get_api_base_url() == "https://api.example.com"


def test_api_base_url_falls_back_to_env_when_secret_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_st = types.SimpleNamespace(secrets={})
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setenv("API_BASE_URL", "https://env.example.com/")
    assert get_api_base_url() == "https://env.example.com"


def test_api_base_url_falls_back_to_local_default(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_st = types.SimpleNamespace(secrets={})
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.delenv("API_BASE_URL", raising=False)
    assert get_api_base_url() == "http://127.0.0.1:8000"


def test_api_base_url_handles_secrets_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenSecrets:
        def get(self, key: str):
            raise RuntimeError("No secrets file")

    monkeypatch.setitem(sys.modules, "streamlit", types.SimpleNamespace(secrets=_BrokenSecrets()))
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9000/")
    assert get_api_base_url() == "http://127.0.0.1:9000"


def test_api_client_default_timeout_is_60s() -> None:
    client = FraudApiClient(base_url="http://127.0.0.1:8000")
    assert client.timeout == 60


def test_normalize_database_url() -> None:
    assert (
        normalize_database_url("postgres://user:pass@host:5432/dbname")
        == "postgresql+psycopg://user:pass@host:5432/dbname"
    )
    assert (
        normalize_database_url("postgresql://user:pass@host:5432/dbname")
        == "postgresql+psycopg://user:pass@host:5432/dbname"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@host:5432/dbname")
        == "postgresql+psycopg://user:pass@host:5432/dbname"
    )
    assert (
        normalize_database_url("sqlite:///./data/fraud_detection.db")
        == "sqlite:///./data/fraud_detection.db"
    )
