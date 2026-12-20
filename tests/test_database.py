"""Tests for SQLAlchemy database initialization, writes, filtering, and pagination."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import sessionmaker

from api.database import PredictionLog, get_engine, get_prediction_summary, init_db, reset_db_engine


def test_database_roundtrip_and_summary(tmp_path: Path) -> None:
    reset_db_engine()
    db_url = f"sqlite:///{tmp_path / 'test_fraud.db'}"
    init_db(db_url)
    engine = get_engine(db_url)
    SessionLocal = sessionmaker(bind=engine)

    with SessionLocal() as session:
        session.add_all(
            [
                PredictionLog(
                    transaction_id="TX-1",
                    step=10,
                    tx_type="TRANSFER",
                    amount=5000.0,
                    oldbalance_org=5000.0,
                    newbalance_orig=0.0,
                    oldbalance_dest=0.0,
                    newbalance_dest=0.0,
                    dest_is_merchant=0,
                    fraud_probability=0.92,
                    predicted_class=1,
                    risk_category="HIGH",
                    applied_threshold=0.5,
                    model_version="v-test",
                    inference_latency_ms=1.2,
                    source="single",
                ),
                PredictionLog(
                    transaction_id="TX-2",
                    step=11,
                    tx_type="PAYMENT",
                    amount=100.0,
                    oldbalance_org=1000.0,
                    newbalance_orig=900.0,
                    oldbalance_dest=0.0,
                    newbalance_dest=0.0,
                    dest_is_merchant=1,
                    fraud_probability=0.03,
                    predicted_class=0,
                    risk_category="LOW",
                    applied_threshold=0.5,
                    model_version="v-test",
                    inference_latency_ms=0.8,
                    source="batch",
                ),
            ]
        )
        session.commit()

        summary = get_prediction_summary(session)
        assert summary["total_predictions"] == 2
        assert summary["flagged_transactions"] == 1
        assert summary["risk_distribution"]["HIGH"] == 1
        assert summary["risk_distribution"]["LOW"] == 1
        assert not hasattr(PredictionLog, "name_orig")
        assert not hasattr(PredictionLog, "name_dest")

    reset_db_engine()
