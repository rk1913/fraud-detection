"""Lightweight operational monitoring and input data drift routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from api.database import get_db
from api.monitoring import compute_input_drift_report, get_optional_model_version

router = APIRouter(prefix="/monitoring", tags=["Monitoring & Drift"])


@router.get("/summary")
def monitoring_summary(
    request: Request,
    window_size: int = Query(500, ge=20, le=5000),
    db: Session = Depends(get_db),
) -> dict:
    """Return API operational metrics and covariate drift check against training stats."""
    monitor = request.app.state.monitor
    predictor = request.app.state.predictor
    ref_stats = predictor.get_drift_reference_stats() if predictor.is_loaded else {}
    drift = compute_input_drift_report(db, ref_stats, window_size=window_size)

    return {
        "model_loaded": predictor.is_loaded,
        "model_version": get_optional_model_version(predictor),
        "service": monitor.snapshot(),
        "input_drift": drift,
        "ground_truth_monitoring": {
            "status": "awaiting_delayed_labels",
            "note": (
                "Production fraud labels are delayed. Real-time accuracy/recall is intentionally "
                "not reported until verified labels are populated in `prediction_logs.verified_label`."
            ),
        },
    }
