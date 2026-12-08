"""
RiskCheck Configuration
All project constants, thresholds, and configuration values.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# ─── Paths ───────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DB_PATH = PROJECT_ROOT / "data" / "riskcheck.db"

# ─── LLM Gateway & Circuit Breaker Configuration ───────────────────────
# Modes:
#   "auto"   -> uses OpenAI-compatible API if LLM_API_KEY is set, else tries local Ollama with circuit-breaker fallback
#   "openai" -> OpenAI-compatible free/cloud API (Groq, OpenRouter, Together, vLLM)
#   "ollama" -> Local Ollama server
#   "none"   -> Pure deterministic ML + Grounded Template mode (zero LLM network calls)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
RISK_SCORER_MODEL = os.getenv("RISK_SCORER_MODEL", "llama-3.1-8b-instant")
CHARGEBACK_MODEL = os.getenv("CHARGEBACK_MODEL", "llama-3.1-8b-instant")

CIRCUIT_BREAKER_FAIL_THRESHOLD = int(os.getenv("CIRCUIT_BREAKER_FAIL_THRESHOLD", "3"))
CIRCUIT_BREAKER_COOLDOWN_SEC = float(os.getenv("CIRCUIT_BREAKER_COOLDOWN_SEC", "30.0"))

# ─── Two-Stage Cascade Configuration ─────────────────────────────────
# Stage 1 calibrated ML probability bounds for routing borderline transactions to Stage 2 LLM
# Calibrated to checkout_25k empirical prevalence (19.68%) and policy tiers
CASCADE_GRAY_ZONE_LOW = float(os.getenv("CASCADE_GRAY_ZONE_LOW", "0.25"))
CASCADE_GRAY_ZONE_HIGH = float(os.getenv("CASCADE_GRAY_ZONE_HIGH", "0.70"))
DEFAULT_DECISION_THRESHOLD = int(os.getenv("DEFAULT_DECISION_THRESHOLD", "37"))

# ─── Risk Score Thresholds ───────────────────────────────────────────
# Aligned with checkout_25k OOT calibration tiers (step_up@1.5%FPR=62, auto_block@0.5%FPR=78)
RISK_THRESHOLDS = {
    "LOW": (0, 24),
    "MEDIUM": (25, 61),
    "HIGH": (62, 77),
    "CRITICAL": (78, 100),
}

# ─── Risk Band → Recommended Actions ────────────────────────────────
RISK_ACTIONS = {
    "LOW": "Fulfill normally. No additional verification needed.",
    "MEDIUM": "Flag for monitoring. Add delivery confirmation with photo proof.",
    "HIGH": "Force prepaid payment. Disable COD. Request additional KYC if new customer.",
    "CRITICAL": "Reject COD. Alert merchant immediately. Escalate to risk team for manual review.",
}

# ─── Financial Assumptions (₹) ──────────────────────────────────────
# Used for computing ₹ cost of false positives and true positive savings
AVG_ORDER_VALUE = 1200.0          # Average order value in ₹
AVG_FRAUD_LOSS = 1800.0           # Average loss per fraudulent return/chargeback in ₹
AVG_CHARGEBACK_OPS_TIME_MIN = 22  # Minutes per manual chargeback response
OPS_COST_PER_HOUR = 350.0         # ₹ cost per hour of ops team time

# ─── Synthetic Data Configuration ────────────────────────────────────
TOTAL_TRANSACTIONS = 10000
FRAUD_RATE = 0.20                 # 20% fraud prevalence (realistic for high-risk segments)
TEST_SPLIT = 0.20                 # 80/20 train/test split
RANDOM_SEED = 42

# ─── Chargeback Reason Codes ────────────────────────────────────────
REASON_CODES = {
    "4853": {
        "network": "Visa",
        "description": "Cardholder Dispute — Not as Described or Defective Merchandise",
        "evidence_required": [
            "product_description",
            "product_photos",
            "delivery_confirmation",
            "customer_communication",
            "return_policy",
        ],
        "deadline_days": 120,
    },
    "4855": {
        "network": "Visa",
        "description": "Cardholder Dispute — Merchandise Not Received",
        "evidence_required": [
            "shipping_tracking",
            "delivery_confirmation",
            "delivery_signature_or_otp",
            "carrier_confirmation",
            "customer_communication",
        ],
        "deadline_days": 120,
    },
    "4837": {
        "network": "Visa",
        "description": "No Cardholder Authorization",
        "evidence_required": [
            "ip_address_log",
            "device_fingerprint",
            "otp_2fa_records",
            "avs_cvv_match",
            "customer_login_history",
        ],
        "deadline_days": 120,
    },
    "4808": {
        "network": "Visa",
        "description": "Authorization-Related Chargeback",
        "evidence_required": [
            "authorization_log",
            "approval_code",
            "transaction_receipt",
            "pos_entry_mode",
        ],
        "deadline_days": 120,
    },
    "4863": {
        "network": "Visa",
        "description": "Cardholder Does Not Recognize Transaction",
        "evidence_required": [
            "transaction_receipt",
            "customer_login_history",
            "ip_address_log",
            "delivery_confirmation",
            "customer_communication",
        ],
        "deadline_days": 120,
    },
    "RuPay-001": {
        "network": "RuPay",
        "description": "Unauthorized Transaction — Cardholder Denies Participation",
        "evidence_required": [
            "upi_transaction_id",
            "device_id",
            "transaction_timestamp",
            "otp_2fa_records",
            "ip_address_log",
        ],
        "deadline_days": 30,
    },
    "RuPay-002": {
        "network": "RuPay",
        "description": "Goods or Services Not Received",
        "evidence_required": [
            "shipping_tracking",
            "delivery_partner_logs",
            "warehouse_dispatch_record",
            "delivery_confirmation",
            "customer_communication",
        ],
        "deadline_days": 30,
    },
}

# ─── Product Categories (Indian E-commerce) ─────────────────────────
PRODUCT_CATEGORIES = [
    "electronics",
    "fashion_clothing",
    "fashion_footwear",
    "mobile_phones",
    "home_appliances",
    "beauty_personal_care",
    "books",
    "grocery_food",
    "jewellery",
    "sports_fitness",
    "toys_games",
    "furniture",
    "kitchen",
    "health_wellness",
]

# High-risk categories for return fraud
HIGH_RISK_CATEGORIES = ["electronics", "mobile_phones", "fashion_clothing", "jewellery"]

# ─── Payment Methods ────────────────────────────────────────────────
PAYMENT_METHODS = {
    "COD": 0.35,       # 35% of orders (high fraud risk)
    "UPI": 0.30,       # 30% of orders
    "credit_card": 0.15,
    "debit_card": 0.12,
    "wallet": 0.05,
    "net_banking": 0.03,
}

# ─── City Tiers ─────────────────────────────────────────────────────
CITY_TIERS = {
    "Tier1": 0.40,  # Mumbai, Delhi, Bangalore, etc.
    "Tier2": 0.35,  # Jaipur, Lucknow, Kochi, etc.
    "Tier3": 0.25,  # Smaller cities/towns
}

# ─── API Configuration ──────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
DASHBOARD_PORT = 8501

# ─── LLM Inference Timeouts ─────────────────────────────────────────
RISK_SCORE_TIMEOUT_SEC = float(os.getenv("RISK_SCORE_TIMEOUT_SEC", "5.0"))
CHARGEBACK_TIMEOUT_SEC = float(os.getenv("CHARGEBACK_TIMEOUT_SEC", "12.0"))
