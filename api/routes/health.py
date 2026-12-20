"""Health, model metadata, and evaluation metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.database import get_db
from api.schemas import HealthResponse, ModelInfoResponse
from src.training.artifact import ArtifactValidationError

router = APIRouter(tags=["System & Model Metadata"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request, db: Session = Depends(get_db)) -> HealthResponse:
    """Service liveness and readiness check."""
    predictor = request.app.state.predictor
    monitor = request.app.state.monitor

    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    model_loaded = bool(predictor.is_loaded)
    overall = "ok" if (db_ok and model_loaded) else "degraded"
    return HealthResponse(
        status=overall,
        model_loaded=model_loaded,
        model_version=predictor.model_version if model_loaded else None,
        model_profile=predictor.model_profile,
        feature_mode=predictor.feature_mode if model_loaded else None,
        config_error=predictor.config_error,
        database_ok=db_ok,
        uptime_seconds=monitor.uptime_seconds,
        synthetic_dataset_warning=predictor.synthetic_dataset_warning,
    )


@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info(request: Request) -> ModelInfoResponse:
    """Return active model version, feature schema, training metadata, and feature importances."""
    predictor = request.app.state.predictor
    try:
        info = predictor.get_model_info()
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return ModelInfoResponse(**info)


@router.get("/metrics")
def get_model_metrics(request: Request) -> dict:
    """Return stored offline evaluation metrics from the active model artifact."""
    predictor = request.app.state.predictor
    try:
        return predictor.get_evaluation_metrics()
    except ArtifactValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
