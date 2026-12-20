"""Strict Pydantic v2 schemas for API requests and responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

TransactionType = Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


class TransactionRequest(BaseModel):
    """Input payload representing a single financial transaction."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional client-provided correlation ID.",
    )
    step: int = Field(..., ge=1, le=100000, description="Time step in hours (PaySim: 1..744).")
    type: TransactionType = Field(..., description="PaySim transaction type.")
    amount: float = Field(..., ge=0.0, le=1e12, description="Transaction amount.")
    oldbalanceOrg: float = Field(..., ge=0.0, le=1e12, description="Sender balance before transaction.")
    newbalanceOrig: float = Field(..., ge=0.0, le=1e12, description="Sender balance after transaction.")
    oldbalanceDest: float = Field(..., ge=0.0, le=1e12, description="Receiver balance before transaction.")
    newbalanceDest: float = Field(..., ge=0.0, le=1e12, description="Receiver balance after transaction.")
    nameOrig: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional sender identifier (not stored or used numerically).",
    )
    nameDest: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional receiver identifier (only 'M' merchant prefix used).",
    )

    @model_validator(mode="after")
    def validate_finite_numbers(self) -> "TransactionRequest":
        import math

        for field_name in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
            val = getattr(self, field_name)
            if not math.isfinite(val):
                raise ValueError(f"{field_name} must be a finite number.")
        return self


class FeatureContribution(BaseModel):
    feature: str
    feature_value: float
    contribution: float
    direction: str


class ExplanationPayload(BaseModel):
    method: str
    base_value: float
    top_features: list[FeatureContribution]
    disclaimer: str


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_class: int = Field(..., ge=0, le=1)
    risk_category: Literal["LOW", "MEDIUM", "HIGH"]
    applied_threshold: float
    model_version: str
    model_name: str
    model_profile: str = "custom_path"
    feature_mode: str = "unknown"
    inference_latency_ms: float
    explanation: Optional[ExplanationPayload] = None
    model_warning: str = ""
    synthetic_dataset_warning: str = ""
    review_notice: str = (
        "Advisory score for manual fraud review only. Do not use for automatic financial blocking."
    )


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=10000)


class BatchPredictionItem(BaseModel):
    row_index: int
    transaction_id: str
    fraud_probability: float
    predicted_class: int
    risk_category: Literal["LOW", "MEDIUM", "HIGH"]
    applied_threshold: float
    model_version: str


class BatchPredictionResponse(BaseModel):
    count: int
    flagged_count: int
    model_version: str
    applied_threshold: float
    total_latency_ms: float
    predictions: list[BatchPredictionItem]


class TransactionHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    transaction_id: str
    step: int
    tx_type: str
    amount: float
    oldbalance_org: float
    newbalance_orig: float
    oldbalance_dest: float
    newbalance_dest: float
    fraud_probability: float
    predicted_class: int
    risk_category: str
    applied_threshold: float
    model_version: str
    inference_latency_ms: float
    source: str
    created_at: datetime


class PaginatedTransactionsResponse(BaseModel):
    items: list[TransactionHistoryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str]
    model_profile: str = "unconfigured"
    feature_mode: Optional[str] = None
    config_error: Optional[str] = None
    database_ok: bool
    uptime_seconds: float
    synthetic_dataset_warning: str = ""


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    model_version: str
    model_name: str
    model_profile: str = "custom_path"
    feature_mode: str = "unknown"
    threshold: float
    feature_names: list[str]
    expected_input_schema: dict[str, Any]
    training_metadata: dict[str, Any]
    global_feature_importance: list[dict[str, Any]]
    shap_summary: list[dict[str, Any]]
    model_warning: str = ""
    synthetic_dataset_warning: str = ""
