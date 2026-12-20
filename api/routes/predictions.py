"""Single, batch JSON, batch CSV prediction, and history endpoints."""

from __future__ import annotations

import io
import logging
import math
from typing import Optional
from uuid import uuid4

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from api.database import PredictionLog, get_db, get_prediction_summary
from api.schemas import (
    BatchPredictionItem,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplanationPayload,
    PaginatedTransactionsResponse,
    PredictionResponse,
    TransactionHistoryItem,
    TransactionRequest,
)
from src.config import get_settings
from src.data.validate_data import validate_inference_dataframe
from src.training.artifact import ArtifactValidationError

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Predictions & History"])


def _request_to_row(tx: TransactionRequest) -> tuple[str, dict]:
    tx_id = tx.transaction_id or f"TX-{uuid4().hex[:12].upper()}"
    row = {
        "step": tx.step,
        "type": tx.type,
        "amount": tx.amount,
        "oldbalanceOrg": tx.oldbalanceOrg,
        "newbalanceOrig": tx.newbalanceOrig,
        "oldbalanceDest": tx.oldbalanceDest,
        "newbalanceDest": tx.newbalanceDest,
        "nameOrig": tx.nameOrig or "",
        "nameDest": tx.nameDest or "",
    }
    return tx_id, row


def _log_predictions(
    db: Session,
    rows: list[dict],
    tx_ids: list[str],
    results: list[dict],
    latency_per_row_ms: float,
    source: str,
) -> None:
    entries: list[PredictionLog] = []
    for tx_id, row, pred in zip(tx_ids, rows, results):
        name_dest = str(row.get("nameDest") or "")
        dest_is_merchant = int(
            name_dest.startswith("M") if name_dest else (str(row["type"]) == "PAYMENT")
        )
        entries.append(
            PredictionLog(
                transaction_id=tx_id,
                step=int(row["step"]),
                tx_type=str(row["type"]),
                amount=float(row["amount"]),
                oldbalance_org=float(row["oldbalanceOrg"]),
                newbalance_orig=float(row["newbalanceOrig"]),
                oldbalance_dest=float(row["oldbalanceDest"]),
                newbalance_dest=float(row["newbalanceDest"]),
                dest_is_merchant=dest_is_merchant,
                fraud_probability=float(pred["fraud_probability"]),
                predicted_class=int(pred["predicted_class"]),
                risk_category=str(pred["risk_category"]),
                applied_threshold=float(pred["applied_threshold"]),
                model_version=str(pred["model_version"]),
                inference_latency_ms=round(float(latency_per_row_ms), 3),
                source=source,
            )
        )
    db.add_all(entries)
    db.commit()


@router.post("/predict", response_model=PredictionResponse)
def predict_single(
    payload: TransactionRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Score a single financial transaction with optional SHAP explanation."""
    predictor = request.app.state.predictor
    monitor = request.app.state.monitor

    tx_id, row = _request_to_row(payload)
    df = pd.DataFrame([row])

    try:
        results, latency_ms = predictor.predict_dataframe(df, include_explanation=True)
    except ArtifactValidationError as exc:
        monitor.record_error()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        monitor.record_error()
        logger.exception("Prediction failure for tx_id=%s", tx_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal inference error occurred.",
        ) from exc

    pred = results[0]
    try:
        _log_predictions(db, [row], [tx_id], results, latency_ms, source="single")
    except Exception:
        db.rollback()
        logger.exception("Failed to persist prediction log for tx_id=%s", tx_id)

    monitor.record_prediction(1, latency_ms)

    explanation = ExplanationPayload(**pred["explanation"]) if pred.get("explanation") else None
    return PredictionResponse(
        transaction_id=tx_id,
        fraud_probability=pred["fraud_probability"],
        predicted_class=pred["predicted_class"],
        risk_category=pred["risk_category"],
        applied_threshold=pred["applied_threshold"],
        model_version=pred["model_version"],
        model_name=pred["model_name"],
        model_profile=pred["model_profile"],
        feature_mode=pred["feature_mode"],
        inference_latency_ms=latency_ms,
        explanation=explanation,
        model_warning=pred["model_warning"],
        synthetic_dataset_warning=pred["synthetic_dataset_warning"],
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> BatchPredictionResponse:
    """Score a batch of transactions submitted as JSON."""
    settings = get_settings()
    predictor = request.app.state.predictor
    monitor = request.app.state.monitor

    if len(payload.transactions) > settings.max_batch_size:
        monitor.record_validation_failure()
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Batch exceeds maximum allowed size of {settings.max_batch_size} rows.",
        )

    tx_ids: list[str] = []
    rows: list[dict] = []
    for tx in payload.transactions:
        tx_id, row = _request_to_row(tx)
        tx_ids.append(tx_id)
        rows.append(row)

    df = pd.DataFrame(rows)
    try:
        results, total_latency_ms = predictor.predict_dataframe(df, include_explanation=False)
    except ArtifactValidationError as exc:
        monitor.record_error()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    avg_latency = total_latency_ms / max(len(rows), 1)
    try:
        _log_predictions(db, rows, tx_ids, results, avg_latency, source="batch")
    except Exception:
        db.rollback()
        logger.exception("Failed to persist batch prediction logs.")

    monitor.record_prediction(len(rows), total_latency_ms)

    items = [
        BatchPredictionItem(
            row_index=i,
            transaction_id=tx_ids[i],
            fraud_probability=pred["fraud_probability"],
            predicted_class=pred["predicted_class"],
            risk_category=pred["risk_category"],
            applied_threshold=pred["applied_threshold"],
            model_version=pred["model_version"],
        )
        for i, pred in enumerate(results)
    ]
    return BatchPredictionResponse(
        count=len(items),
        flagged_count=sum(item.predicted_class for item in items),
        model_version=results[0]["model_version"],
        applied_threshold=results[0]["applied_threshold"],
        total_latency_ms=total_latency_ms,
        predictions=items,
    )


@router.post("/predict/batch/csv", response_model=BatchPredictionResponse)
async def predict_batch_csv(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> BatchPredictionResponse:
    """Validate and score an uploaded CSV file of financial transactions."""
    settings = get_settings()
    predictor = request.app.state.predictor
    monitor = request.app.state.monitor

    filename = (file.filename or "").lower()
    if not filename.endswith(".csv"):
        monitor.record_validation_failure()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv file uploads are accepted.",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        monitor.record_validation_failure()
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded file exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        monitor.record_validation_failure()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not parse CSV file.",
        ) from exc

    is_valid, errors = validate_inference_dataframe(df)
    if not is_valid:
        monitor.record_validation_failure()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": "CSV schema validation failed.", "errors": errors},
        )

    if len(df) > settings.max_batch_size:
        monitor.record_validation_failure()
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"CSV contains {len(df)} rows; maximum allowed is {settings.max_batch_size}.",
        )

    tx_ids = [
        str(val) if pd.notna(val) and str(val).strip() else f"CSV-{uuid4().hex[:10].upper()}"
        for val in (
            df["transaction_id"].tolist()
            if "transaction_id" in df.columns
            else [None] * len(df)
        )
    ]

    try:
        results, total_latency_ms = predictor.predict_dataframe(df, include_explanation=False)
    except ArtifactValidationError as exc:
        monitor.record_error()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    rows = df.to_dict(orient="records")
    avg_latency = total_latency_ms / max(len(rows), 1)
    try:
        _log_predictions(db, rows, tx_ids, results, avg_latency, source="batch_csv")
    except Exception:
        db.rollback()
        logger.exception("Failed to persist CSV batch prediction logs.")

    monitor.record_prediction(len(rows), total_latency_ms)

    items = [
        BatchPredictionItem(
            row_index=i,
            transaction_id=tx_ids[i],
            fraud_probability=pred["fraud_probability"],
            predicted_class=pred["predicted_class"],
            risk_category=pred["risk_category"],
            applied_threshold=pred["applied_threshold"],
            model_version=pred["model_version"],
        )
        for i, pred in enumerate(results)
    ]
    return BatchPredictionResponse(
        count=len(items),
        flagged_count=sum(item.predicted_class for item in items),
        model_version=results[0]["model_version"],
        applied_threshold=results[0]["applied_threshold"],
        total_latency_ms=total_latency_ms,
        predictions=items,
    )


@router.get("/transactions", response_model=PaginatedTransactionsResponse)
def list_transactions(
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
    risk_category: Optional[str] = Query(None, pattern="^(LOW|MEDIUM|HIGH)$"),
    predicted_class: Optional[int] = Query(None, ge=0, le=1),
    tx_type: Optional[str] = Query(None, pattern="^(PAYMENT|TRANSFER|CASH_OUT|DEBIT|CASH_IN)$"),
    db: Session = Depends(get_db),
) -> PaginatedTransactionsResponse:
    """Return paginated, filterable transaction prediction history."""
    filters = []
    if risk_category is not None:
        filters.append(PredictionLog.risk_category == risk_category)
    if predicted_class is not None:
        filters.append(PredictionLog.predicted_class == predicted_class)
    if tx_type is not None:
        filters.append(PredictionLog.tx_type == tx_type)

    count_stmt = select(func.count(PredictionLog.id))
    data_stmt = select(PredictionLog)
    if filters:
        count_stmt = count_stmt.where(*filters)
        data_stmt = data_stmt.where(*filters)

    total = int(db.scalar(count_stmt) or 0)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size

    rows = db.scalars(
        data_stmt.order_by(desc(PredictionLog.created_at)).offset(offset).limit(page_size)
    ).all()

    return PaginatedTransactionsResponse(
        items=[TransactionHistoryItem.model_validate(r) for r in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/transactions/summary")
def transactions_summary(db: Session = Depends(get_db)) -> dict:
    """Return real aggregate summary counts for the dashboard overview."""
    return get_prediction_summary(db)
