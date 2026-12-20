"""SQLAlchemy 2.0 database layer supporting SQLite now and PostgreSQL later."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional
from uuid import uuid4

from sqlalchemy import (
    DateTime,
    Float,
    Index,
    Integer,
    String,
    create_engine,
    func,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


class PredictionLog(Base):
    """Stores scored transaction metadata without unnecessary personal/account identifiers."""

    __tablename__ = "prediction_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    transaction_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    step: Mapped[int] = mapped_column(Integer, nullable=False)
    tx_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    oldbalance_org: Mapped[float] = mapped_column(Float, nullable=False)
    newbalance_orig: Mapped[float] = mapped_column(Float, nullable=False)
    oldbalance_dest: Mapped[float] = mapped_column(Float, nullable=False)
    newbalance_dest: Mapped[float] = mapped_column(Float, nullable=False)
    dest_is_merchant: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    applied_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    inference_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="single")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    # Placeholder column for future delayed ground-truth feedback ingestion
    verified_label: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, default=None)

    __table_args__ = (
        Index("ix_prediction_logs_created_risk", "created_at", "risk_category"),
        Index("ix_prediction_logs_model_created", "model_version", "created_at"),
    )


_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker[Session]] = None
_active_db_url: Optional[str] = None


def normalize_database_url(database_url: str) -> str:
    """Normalize PostgreSQL URL schemes to SQLAlchemy 2.0 + psycopg v3 driver."""
    url = database_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url.removeprefix("postgres://")
    if url.startswith("postgresql://") and not url.startswith("postgresql+"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def _ensure_sqlite_dir(database_url: str) -> None:
    if database_url.startswith("sqlite:///"):
        raw = database_url.removeprefix("sqlite:///")
        if raw and raw != ":memory:":
            Path(raw).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def get_engine(database_url: Optional[str] = None) -> Engine:
    """Create or return the singleton SQLAlchemy engine."""
    global _engine, _SessionLocal, _active_db_url
    url = normalize_database_url(database_url or get_settings().database_url)
    if _engine is not None and _active_db_url == url:
        return _engine

    _ensure_sqlite_dir(url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    _engine = create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    _active_db_url = url
    return _engine


def init_db(database_url: Optional[str] = None) -> None:
    """Initialize database schema idempotently."""
    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialized successfully (%s)", engine.url.render_as_string(hide_password=True))


def reset_db_engine() -> None:
    """Dispose cached engine (used by automated tests switching DB URLs)."""
    global _engine, _SessionLocal, _active_db_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
    _active_db_url = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a managed database session."""
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
    finally:
        session.close()


def get_prediction_summary(session: Session) -> dict[str, object]:
    """Aggregate overview metrics directly from stored prediction logs."""
    total = int(session.scalar(select(func.count(PredictionLog.id))) or 0)
    flagged = int(
        session.scalar(
            select(func.count(PredictionLog.id)).where(PredictionLog.predicted_class == 1)
        )
        or 0
    )
    avg_prob = float(session.scalar(select(func.avg(PredictionLog.fraud_probability))) or 0.0)
    avg_latency = float(session.scalar(select(func.avg(PredictionLog.inference_latency_ms))) or 0.0)

    risk_rows = session.execute(
        select(PredictionLog.risk_category, func.count(PredictionLog.id)).group_by(
            PredictionLog.risk_category
        )
    ).all()
    risk_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    for cat, cnt in risk_rows:
        risk_counts[str(cat)] = int(cnt)

    return {
        "total_predictions": total,
        "flagged_transactions": flagged,
        "flagged_rate": round(flagged / total, 6) if total > 0 else 0.0,
        "avg_fraud_probability": round(avg_prob, 6),
        "avg_latency_ms": round(avg_latency, 3),
        "risk_distribution": risk_counts,
    }
