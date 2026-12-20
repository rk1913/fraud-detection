"""Lightweight thread-safe operational monitoring and input drift detection."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Optional

import numpy as np
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from api.database import PredictionLog


class OperationalMonitor:
    """Tracks API availability, counts, latencies, errors, and validation failures."""

    def __init__(self, max_latency_samples: int = 2000) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.prediction_requests = 0
        self.transactions_scored = 0
        self.api_errors = 0
        self.validation_failures = 0
        self._latencies_ms: deque[float] = deque(maxlen=max_latency_samples)

    def record_prediction(self, count: int, latency_ms: float) -> None:
        with self._lock:
            self.prediction_requests += 1
            self.transactions_scored += count
            self._latencies_ms.append(float(latency_ms))

    def record_error(self) -> None:
        with self._lock:
            self.api_errors += 1

    def record_validation_failure(self) -> None:
        with self._lock:
            self.validation_failures += 1

    @property
    def uptime_seconds(self) -> float:
        return round(time.monotonic() - self.started_at, 2)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lats = list(self._latencies_ms)
            if lats:
                arr = np.asarray(lats, dtype=np.float64)
                p50 = round(float(np.percentile(arr, 50)), 3)
                p95 = round(float(np.percentile(arr, 95)), 3)
                mean_lat = round(float(np.mean(arr)), 3)
            else:
                p50 = p95 = mean_lat = 0.0
            return {
                "uptime_seconds": self.uptime_seconds,
                "prediction_requests": self.prediction_requests,
                "transactions_scored": self.transactions_scored,
                "api_errors": self.api_errors,
                "validation_failures": self.validation_failures,
                "latency_ms": {
                    "mean": mean_lat,
                    "p50": p50,
                    "p95": p95,
                    "sample_count": len(lats),
                },
            }


def compute_input_drift_report(
    session: Session,
    reference_stats: dict[str, dict[str, float]],
    window_size: int = 500,
) -> dict[str, Any]:
    """Compare recent input feature distributions against training reference statistics.

    Note: Input data drift indicates covariate shift, NOT confirmed model accuracy
    degradation. Ground-truth fraud labels arrive with delay in production.
    """
    if not reference_stats:
        return {
            "status": "unavailable",
            "reason": "No training reference statistics stored in the active model artifact.",
            "features": {},
            "note": (
                "Input drift checks monitor distribution shift only; actual fraud precision/recall "
                "cannot be computed without verified delayed ground-truth labels."
            ),
        }

    stmt = (
        select(
            PredictionLog.amount,
            PredictionLog.oldbalance_org,
            PredictionLog.newbalance_orig,
            PredictionLog.oldbalance_dest,
            PredictionLog.newbalance_dest,
        )
        .order_by(desc(PredictionLog.created_at))
        .limit(window_size)
    )
    rows = session.execute(stmt).all()
    if len(rows) < 20:
        return {
            "status": "insufficient_data",
            "sample_size": len(rows),
            "min_required": 20,
            "features": {},
            "note": (
                "At least 20 scored transactions are required for drift comparison. "
                "Input drift is distinct from verified model performance degradation."
            ),
        }

    col_map = {
        "amount": 0,
        "oldbalanceOrg": 1,
        "newbalanceOrig": 2,
        "oldbalanceDest": 3,
        "newbalanceDest": 4,
    }
    feature_reports: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for feat_name, ref in reference_stats.items():
        if feat_name not in col_map:
            continue
        idx = col_map[feat_name]
        vals = np.asarray([float(r[idx]) for r in rows], dtype=np.float64)
        cur_mean = float(np.mean(vals))
        cur_median = float(np.median(vals))
        ref_mean = float(ref.get("mean", 0.0))
        ref_std = max(float(ref.get("std", 1.0)), 1e-6)
        z_shift = abs(cur_mean - ref_mean) / ref_std

        severity = "none"
        if z_shift >= 1.0:
            severity = "high"
            drifted_features.append(feat_name)
        elif z_shift >= 0.5:
            severity = "moderate"
            drifted_features.append(feat_name)

        feature_reports[feat_name] = {
            "reference_mean": round(ref_mean, 2),
            "current_mean": round(cur_mean, 2),
            "reference_median": round(float(ref.get("p50", 0.0)), 2),
            "current_median": round(cur_median, 2),
            "standardized_mean_shift": round(z_shift, 4),
            "drift_flag": severity,
        }

    return {
        "status": "drift_detected" if drifted_features else "stable",
        "sample_size": len(rows),
        "drifted_features": drifted_features,
        "features": feature_reports,
        "note": (
            "Input data drift reflects changes in incoming transaction feature distributions "
            "compared to training data. It does NOT confirm accuracy loss without verified "
            "delayed ground-truth labels."
        ),
    }


class SimpleRateLimiter:
    """In-memory per-client fixed-window request limiter suitable for single-instance hosting."""

    def __init__(self, requests_per_minute: int = 120) -> None:
        self.limit = requests_per_minute
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[int, int]] = {}

    def allow(self, client_key: str) -> bool:
        if self.limit <= 0:
            return True
        current_minute = int(time.time() // 60)
        with self._lock:
            window, count = self._buckets.get(client_key, (current_minute, 0))
            if window != current_minute:
                self._buckets[client_key] = (current_minute, 1)
                return True
            if count >= self.limit:
                return False
            self._buckets[client_key] = (current_minute, count + 1)
            return True


def build_monitor_singleton() -> OperationalMonitor:
    return OperationalMonitor()


def get_optional_model_version(predictor: Optional[Any]) -> Optional[str]:
    if predictor is not None and predictor.is_loaded:
        return predictor.model_version
    return None
