"""Thin HTTP client connecting the Streamlit dashboard to the FastAPI backend.

No ML inference logic lives in the dashboard. All predictions, history, monitoring,
and model metadata are fetched strictly from FastAPI.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import requests


class ApiClientError(RuntimeError):
    """Structured error raised when FastAPI returns an error or is unreachable."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def get_api_base_url() -> str:
    """Resolve API base URL from Streamlit secrets, env var, or local default."""
    try:
        import streamlit as st  # noqa: PLC0415

        secret_url = st.secrets.get("API_BASE_URL")
        if secret_url:
            return str(secret_url).rstrip("/")
    except Exception:
        # Running outside Streamlit or no secrets.toml configured; fall back cleanly.
        pass
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class FraudApiClient:
    """Reusable client for all FastAPI endpoints."""

    def __init__(self, base_url: Optional[str] = None, timeout: int = 60) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        timeout = kwargs.pop("timeout", self.timeout)
        try:
            resp = requests.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as exc:
            raise ApiClientError(
                f"Cannot reach FastAPI backend at {self.base_url}. Ensure the API server is running."
            ) from exc

        if resp.status_code >= 400:
            try:
                body = resp.json()
                detail = body.get("detail", resp.text)
            except ValueError:
                detail = resp.text
            raise ApiClientError(str(detail), status_code=resp.status_code)

        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def model_info(self) -> dict[str, Any]:
        return self._request("GET", "/model/info")

    def metrics(self) -> dict[str, Any]:
        return self._request("GET", "/metrics")

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict", json=payload)

    def predict_batch_csv(self, filename: str, content: bytes) -> dict[str, Any]:
        files = {"file": (filename, content, "text/csv")}
        return self._request("POST", "/predict/batch/csv", files=files, timeout=90)

    def transactions(
        self,
        page: int = 1,
        page_size: int = 25,
        risk_category: Optional[str] = None,
        predicted_class: Optional[int] = None,
        tx_type: Optional[str] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if risk_category:
            params["risk_category"] = risk_category
        if predicted_class is not None:
            params["predicted_class"] = predicted_class
        if tx_type:
            params["tx_type"] = tx_type
        return self._request("GET", "/transactions", params=params)

    def transactions_summary(self) -> dict[str, Any]:
        return self._request("GET", "/transactions/summary")

    def monitoring_summary(self) -> dict[str, Any]:
        return self._request("GET", "/monitoring/summary")
