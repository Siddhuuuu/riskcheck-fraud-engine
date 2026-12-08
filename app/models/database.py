"""
RiskCheck — Database Layer
SQLAlchemy ORM models + database initialization for SQLite.
"""
from sqlalchemy import (
    create_engine, Column, Integer, Float, String, Boolean, DateTime, Text,
    ForeignKey
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from datetime import datetime
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from app.config import DB_PATH, DATA_DIR

Base = declarative_base()


# ─── ORM Models ─────────────────────────────────────────────────────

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
    created_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String, default="completed")

    # Ground truth labels (known in synthetic data, unknown in production)
    is_fraud = Column(Boolean, nullable=True)
    fraud_type = Column(String, nullable=True)  # "return_fraud", "friendly_fraud", etc.

    # Delivery info
    delivery_tracking_id = Column(String)
    delivery_confirmed = Column(Boolean, default=False)
    delivery_date = Column(String)
    delivery_otp_verified = Column(Boolean, default=False)

    # Device / IP info
    customer_ip = Column(String)
    device_fingerprint = Column(String)

    # Dataset split
    dataset_split = Column(String, default="train")  # "train" or "test"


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
    transaction_id = Column(String, ForeignKey("transactions.id"), index=True)
    score = Column(Integer, nullable=False)
    risk_band = Column(String, nullable=False)
    reasoning = Column(Text)
    recommended_action = Column(Text)
    model_version = Column(String)
    inference_time_ms = Column(Float)
    scored_at = Column(DateTime, default=datetime.utcnow)


class Chargeback(Base):
    __tablename__ = "chargebacks"

    id = Column(String, primary_key=True)
    transaction_id = Column(String, ForeignKey("transactions.id"), index=True)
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
    evidence_checklist = Column(Text)  # JSON string
    generation_time_seconds = Column(Float)
    generated_at = Column(DateTime, default=datetime.utcnow)
    outcome = Column(String)  # "won", "lost", "pending"


# ─── Database Initialization ────────────────────────────────────────

def get_engine():
    """Create the SQLAlchemy engine for SQLite."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
    return engine


def init_db():
    """Create all tables if they don't exist."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    return engine


def get_session() -> Session:
    """Get a new database session."""
    engine = get_engine()
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def reset_db():
    """Drop and recreate all tables (for development/testing)."""
    engine = get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


if __name__ == "__main__":
    print("Initializing RiskCheck database...")
    init_db()
    print(f"Database created at: {DB_PATH}")
