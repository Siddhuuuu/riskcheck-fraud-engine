"""
RiskCheck — Pydantic Schemas
Request/response models for the API and internal data contracts.
"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from enum import Enum


# ─── Enums ───────────────────────────────────────────────────────────

class RiskBand(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class PaymentMethod(str, Enum):
    COD = "COD"
    UPI = "UPI"
    CREDIT_CARD = "credit_card"
    DEBIT_CARD = "debit_card"
    WALLET = "wallet"
    NET_BANKING = "net_banking"


class CityTier(str, Enum):
    TIER1 = "Tier1"
    TIER2 = "Tier2"
    TIER3 = "Tier3"


class ChargebackStatus(str, Enum):
    OPEN = "OPEN"
    EVIDENCE_GENERATED = "EVIDENCE_GENERATED"
    SUBMITTED = "SUBMITTED"
    WON = "WON"
    LOST = "LOST"


# ─── Risk Scoring ───────────────────────────────────────────────────

class RiskScoreRequest(BaseModel):
    """Input for the return-risk scorer."""
    transaction_id: str
    order_amount: float = Field(..., ge=0, description="Order value in ₹")
    product_category: str
    payment_method: str
    customer_return_rate: float = Field(0.0, ge=0.0, le=1.0)
    customer_dispute_count: int = Field(0, ge=0)
    customer_account_age_days: int = Field(0, ge=0)
    orders_last_30_days: int = Field(0, ge=0)
    first_order: bool = False
    delivery_pincode_tier: str = "Tier1"
    time_of_day: str = "afternoon"
    basket_has_multiple_high_value: bool = False
    discount_percentage: float = Field(0.0, ge=0.0, le=100.0)


class RiskScoreResponse(BaseModel):
    """Output from the return-risk scorer."""
    transaction_id: str
    risk_score: int = Field(..., ge=0, le=100)
    risk_band: RiskBand
    top_reasons: list[str]
    recommended_action: str
    false_positive_cost: str
    inference_time_ms: float
    model_used: str
    scored_at: str


# ─── Chargeback / Dispute ───────────────────────────────────────────

class ChargebackRequest(BaseModel):
    """Input for the chargeback evidence engine."""
    transaction_id: str
    order_id: str
    reason_code: str = Field(..., description="Visa/RuPay reason code e.g. '4855'")
    merchant_name: str = "Merchant"
    chargeback_filed_date: Optional[str] = None
    # Optional order context (auto-fetched from DB if available)
    order_amount: Optional[float] = None
    product_category: Optional[str] = None
    payment_method: Optional[str] = None
    customer_email_hash: Optional[str] = None
    delivery_tracking_id: Optional[str] = None
    delivery_confirmed: Optional[bool] = None
    delivery_date: Optional[str] = None
    delivery_otp_verified: Optional[bool] = None
    customer_ip: Optional[str] = None
    device_fingerprint: Optional[str] = None
    customer_login_post_delivery: Optional[bool] = None
    return_requested: Optional[bool] = None


class EvidenceItem(BaseModel):
    """A single piece of evidence for a chargeback dispute."""
    evidence_type: str
    status: str  # "found", "missing", "partial"
    detail: str


class ChargebackResponse(BaseModel):
    """Output from the chargeback evidence engine."""
    transaction_id: str
    order_id: str
    reason_code: str
    reason_description: str
    network: str
    filing_deadline: str
    days_remaining: int
    win_probability: float = Field(..., ge=0.0, le=1.0)
    evidence_items: list[EvidenceItem]
    evidence_completeness: float = Field(..., ge=0.0, le=1.0)
    dispute_letter: str
    ops_time_saved_minutes: float
    generation_time_seconds: float
    model_used: str


# ─── Transaction (for dashboard) ────────────────────────────────────

class TransactionRecord(BaseModel):
    """A transaction record as displayed in the dashboard."""
    id: str
    merchant_id: str
    customer_id: str
    order_amount: float
    product_category: str
    payment_method: str
    city_tier: str
    created_at: str
    is_fraud: Optional[bool] = None  # Ground truth (None in production)
    risk_score: Optional[int] = None
    risk_band: Optional[str] = None


# ─── Evaluation Metrics ─────────────────────────────────────────────

class EvaluationMetrics(BaseModel):
    """Metrics from evaluating the risk scorer on held-out test set."""
    total_test_samples: int
    fraud_samples: int
    legit_samples: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    auroc: Optional[float] = None
    false_positive_rate: float
    fp_cost_inr: float       # ₹ cost of false positives
    tp_savings_inr: float    # ₹ saved by true positives
    fn_loss_inr: float       # ₹ lost due to missed fraud
    net_impact_inr: float    # Bottom line: tp_savings - fp_cost
    avg_inference_time_ms: float
    threshold_used: int      # Risk score threshold used for binary classification


class ChargebackMetrics(BaseModel):
    """Metrics from evaluating the chargeback evidence engine."""
    total_disputes_processed: int
    avg_evidence_completeness: float
    avg_win_probability: float
    avg_generation_time_seconds: float
    reason_code_accuracy: float
    avg_ops_time_saved_minutes: float
