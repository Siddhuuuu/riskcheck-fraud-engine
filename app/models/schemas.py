"""
RiskCheck — Pydantic Schemas
Request/response models for the API and internal data contracts.
"""
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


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
    """Input for the two-stage cascade fraud & return-risk scorer."""

    transaction_id: str
    customer_id: Optional[str] = None
    merchant_id: Optional[str] = None
    order_amount: float = Field(..., ge=0, description="Order value in ₹")
    product_category: str
    payment_method: str
    customer_return_rate: float = Field(0.0, ge=0.0, le=1.0)
    customer_dispute_count: int = Field(0, ge=0)
    customer_account_age_days: int = Field(0, ge=0)
    orders_last_30_days: Optional[int] = Field(None, ge=0)
    first_order: Optional[bool] = None
    delivery_pincode_tier: str = "Tier1"
    time_of_day: str = "afternoon"
    basket_has_multiple_high_value: bool = False
    discount_percentage: float = Field(0.0, ge=0.0, le=100.0)
    device_fingerprint: Optional[str] = None
    customer_ip: Optional[str] = None
    email_domain: Optional[str] = None
    timestamp_sec: Optional[float] = None
    # Control flags for production cascade / dry-run evaluation
    enable_llm_review: bool = Field(
        False,
        description="Enable Stage 2 LLM review only when Stage 1 probability falls in gray zone.",
    )
    commit_to_feature_store: bool = Field(
        True,
        description="Whether to record this event into the CausalFeatureStore after feature extraction.",
    )


class RiskScoreResponse(BaseModel):
    """Output from the two-stage cascade risk scorer."""

    transaction_id: str
    risk_score: int = Field(..., ge=0, le=100)
    calibrated_probability: float = Field(0.0, ge=0.0, le=1.0)
    risk_band: RiskBand
    top_reasons: list[str]
    recommended_action: str
    false_positive_cost: str
    inference_time_ms: float
    model_used: str
    cascade_stage: str = "stage1_ml"
    llm_invoked: bool = False
    causal_signals: dict[str, Any] = Field(default_factory=dict)
    scored_at: str


# ─── Chargeback / Dispute ───────────────────────────────────────────

class ChargebackRequest(BaseModel):
    """Input for the chargeback evidence & rebuttal pipeline."""

    transaction_id: str
    order_id: str
    reason_code: str = Field(..., description="Visa/RuPay reason code e.g. '4855'")
    merchant_name: str = "Merchant"
    chargeback_filed_date: Optional[str] = None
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
    """Output from the chargeback evidence & groundedness pipeline."""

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
    groundedness_passed: bool = True
    hallucination_flags: list[str] = Field(default_factory=list)
    evidence_citation_rate: float = 1.0
    circuit_state: str = "CLOSED"


# ─── Transaction (for dashboard / API list) ─────────────────────────

class TransactionRecord(BaseModel):
    """A transaction record joined with latest risk score."""

    id: str
    merchant_id: str
    customer_id: str
    order_amount: float
    product_category: str
    payment_method: str
    city_tier: str
    created_at: str
    is_fraud: Optional[bool] = None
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
    pr_auc: Optional[float] = None
    brier_score: Optional[float] = None
    false_positive_rate: float
    fp_cost_inr: float
    tp_savings_inr: float
    fn_loss_inr: float
    net_impact_inr: float
    avg_inference_time_ms: float
    p50_inference_time_ms: float = 0.0
    p95_inference_time_ms: float = 0.0
    p99_inference_time_ms: float = 0.0
    threshold_used: int


class ChargebackMetrics(BaseModel):
    """Measured telemetry from processed chargeback disputes (zero simulated values)."""

    total_disputes_processed: int
    avg_evidence_completeness: float
    avg_win_probability: float
    avg_generation_time_seconds: float
    groundedness_pass_rate: float
    avg_evidence_citation_rate: float
    avg_ops_time_saved_minutes: float
