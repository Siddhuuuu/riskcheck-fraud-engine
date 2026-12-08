"""
RiskCheck — Database Layer
Pooled SQLAlchemy engine with SQLite WAL concurrency, indexed tables, and telemetry columns.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from app.config import DATA_DIR, DB_PATH

Base = declarative_base()


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(String, primary_key=True)
    merchant_id = Column(String, nullable=False, index=True)
    customer_id = Column(String, nullable=False, index=True)
    order_amount = Column(Float, nullable=False)
    product_category = Column(String, nullable=False)
    payment_method = Column(String, nullable=False)
    city_tier = Column(String, nullable=False)
    delivery_pincode = Column(String)
    discount_percentage = Column(Float, default=0.0)
    basket_has_multiple_high_value = Column(Boolean, default=False)
    time_of_day = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    timestamp_sec = Column(Float, default=0.0, index=True)
    status = Column(String, default="completed")

    is_fraud = Column(Boolean, nullable=True)
    fraud_type = Column(String, nullable=True)

    delivery_tracking_id = Column(String)
    delivery_confirmed = Column(Boolean, default=False)
    delivery_date = Column(String)
    delivery_otp_verified = Column(Boolean, default=False)

    customer_ip = Column(String, index=True)
    device_fingerprint = Column(String, index=True)

    dataset_split = Column(String, default="train", index=True)


class Customer(Base):
    __tablename__ = "customers"

    id = Column(String, primary_key=True)
    email_hash = Column(String)
    return_rate = Column(Float, default=0.0)
    dispute_count = Column(Integer, default=0)
    lifetime_value = Column(Float, default=0.0)
    total_orders = Column(Integer, default=0)
    account_age_days = Column(Integer, default=0)
    orders_last_30_days = Column(Integer, default=0)
    first_order = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class RiskScore(Base):
    __tablename__ = "risk_scores"

    id = Column(Integer, primary_key=True, autoincrement=True)
    # Indexed external/internal transaction reference (no hard FK so live external IDs persist cleanly)
    transaction_id = Column(String, index=True, nullable=False)
    score = Column(Integer, nullable=False)
    calibrated_probability = Column(Float, default=0.0)
    risk_band = Column(String, nullable=False, index=True)
    reasoning = Column(Text)
    recommended_action = Column(Text)
    model_version = Column(String)
    inference_time_ms = Column(Float, default=0.0)
    scored_at = Column(DateTime, default=datetime.utcnow, index=True)


class Chargeback(Base):
    __tablename__ = "chargebacks"

    id = Column(String, primary_key=True)
    transaction_id = Column(String, index=True, nullable=False)
    order_id = Column(String, nullable=False)
    reason_code = Column(String, nullable=False)
    merchant_name = Column(String)
    filed_at = Column(DateTime, default=datetime.utcnow)
    deadline = Column(DateTime)
    status = Column(String, default="OPEN")
    win_probability = Column(Float)
    evidence_completeness = Column(Float)


class DisputeLetter(Base):
    __tablename__ = "dispute_letters"

    id = Column(Integer, primary_key=True, autoincrement=True)
    chargeback_id = Column(String, ForeignKey("chargebacks.id"), index=True)
    letter_text = Column(Text, nullable=False)
    evidence_checklist = Column(Text)
    generation_time_seconds = Column(Float, default=0.0)
    groundedness_passed = Column(Boolean, default=True)
    citation_ratio = Column(Float, default=1.0)
    hallucination_flags = Column(Text, default="")
    generated_at = Column(DateTime, default=datetime.utcnow)
    outcome = Column(String)


# ─── Singleton Engine & Pooled Sessions ─────────────────────────────

_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None
_engine_path: str | None = None


def _configure_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def get_engine() -> Engine:
    """Return cached SQLAlchemy Engine with SQLite WAL concurrency pragmas."""
    global _engine, _SessionLocal, _engine_path
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = str(DB_PATH)
    if _engine is None or _engine_path != target:
        _engine = create_engine(
            f"sqlite:///{target}",
            echo=False,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
        )
        event.listen(_engine, "connect", _configure_sqlite_pragmas)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
        _engine_path = target
    return _engine


def init_db() -> Engine:
    """Create all tables cleanly (and recreate legacy DBs missing upgraded telemetry columns)."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    # Handle lightweight column evolution on existing local dev SQLite DBs cleanly
    with engine.connect() as conn:
        for table, col_def in [
            ("transactions", "timestamp_sec FLOAT DEFAULT 0.0"),
            ("risk_scores", "calibrated_probability FLOAT DEFAULT 0.0"),
            ("dispute_letters", "groundedness_passed BOOLEAN DEFAULT 1"),
            ("dispute_letters", "citation_ratio FLOAT DEFAULT 1.0"),
            ("dispute_letters", "hallucination_flags TEXT DEFAULT ''"),
        ]:
            try:
                conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {col_def}")
                conn.commit()
            except Exception:
                pass
    return engine


def get_session() -> Session:
    """Return a pooled Session instance."""
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session context manager guaranteeing cleanup."""
    session = get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_db() -> Engine:
    """Drop and recreate all tables cleanly."""
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


if __name__ == "__main__":
    print("Initializing RiskCheck database...")
    init_db()
    print(f"Database ready at: {DB_PATH}")
