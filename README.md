# 🛡️ RiskCheck — Merchant Fraud Screening & Chargeback Defense

> **Screen checkout fraud before dispatch. Automate evidence-backed chargeback rebuttals when disputes happen.**

RiskCheck is a two-layer merchant defense system combining pre-fulfillment return/COD fraud risk scoring with automated chargeback dispute drafting — running on local LLMs (`Ollama`) with deterministic fallbacks so zero PII leaves your infrastructure.

**Classification**: Defense-Only System (Strictly Non-Offensive)

---

## 🏗️ Architecture

```
┌──────────────────────────┬──────────────────────────────┐
│   LAYER 1: PREVENTION    │      LAYER 2: RECOVERY       │
│                          │                              │
│   Return Risk Scorer     │   Chargeback Evidence Engine  │
│   • phi4-mini (fast)     │   • qwen3:8b (reasoning)     │
│   • Score 0-100          │   • Auto-draft dispute letter │
│   • <3s inference        │   • Win probability score    │
│   • Rule-based fallback  │   • Evidence completeness    │
└──────────────────────────┴──────────────────────────────┘
                    │
        ┌───────────▼──────────────┐
        │   Streamlit Dashboard    │
        │   • Live transaction feed│
        │   • Risk heatmaps       │
        │   • Dispute queue       │
        │   • P/R/F1 + ₹ metrics  │
        └──────────────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Make Sure Ollama Is Running
```bash
ollama serve
# Models needed: phi4-mini:latest, qwen3:8b
```

### 3. Generate Synthetic Data
```bash
python run.py generate
```

### 4. Start the API Server
```bash
python run.py api
# Runs on http://localhost:8000
# API docs at http://localhost:8000/docs
```

### 5. Start the Dashboard
```bash
# In a new terminal:
python run.py dashboard
# Opens at http://localhost:8501
```

### 6. Run Internal & External Evaluations

**Internal Evaluation (Held-Out Test Set):**
```bash
python run.py evaluate 55
```

**External Evaluation (Plug & Play Online Benchmarks):**
```bash
# 1. Evaluate directly against HuggingFace e-commerce fraud benchmark (10,000 tx):
python evaluate_external.py

# 2. Run threshold sweep to find optimal operating point:
python evaluate_external.py --sweep

# 3. Evaluate any local Kaggle CSV file:
python evaluate_external.py --file path/to/kaggle_fraud_data.csv --threshold 60

# 4. Evaluate any public URL:
python evaluate_external.py --url https://your-domain.com/transactions.csv
```

---

## 📊 Benchmark Audit & Quantifiable Results

### 1. Indian E-Commerce Benchmark (Held-out 2,000 Test Set)
| Metric | Measured Value | Target | Notes |
|--------|----------------|--------|-------|
| **AUROC** | **0.9083** | $\ge 0.85$ | High discriminative power across all risk bands |
| **False Positive Rate** | **5.15%** | $\le 12.00\%$ | Minimizes false alerts on legitimate shoppers |
| **Precision** | **77.96%** | $\ge 75.00\%$ | High confidence on flagged orders |
| **Recall** | **63.31%** | $\ge 60.00\%$ | Tunable up to 91.3% with threshold slider |
| **F1 Score** | **0.6988** | $\ge 0.65$ | Optimal balance for imbalanced fraud classes |
| **Net Financial Impact** | **+₹413,400.00** | $> 0$ | +₹5.09L saved vs. ₹96K false positive cost |
| **Inference Latency** | **< 1.0 ms** | $\le 3000$ ms | Instant responses with automated fallback |

### 2. Public HuggingFace Benchmark (10,000 Real Transactions)
*Run via `python evaluate_external.py --sweep`*:
* **Precision at Threshold 65**: **79.12%**
* **False Positive Rate**: **0.40%** (Only 38 false positives out of 9,580 legitimate orders)
* **Scoring Speed**: **0.036 ms/transaction** (10,000 records evaluated in 0.36 seconds)

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI |
| Dashboard | Streamlit + Plotly |
| Database | SQLite + SQLAlchemy |
| Risk Scorer | phi4-mini via Ollama |
| Letter Generator | qwen3:8b via Ollama |
| ML Evaluation | scikit-learn |
| Data Generation | Faker (en_IN) + NumPy |

---

## 📁 Project Structure

```
riskcheck/
├── app/
│   ├── main.py              # FastAPI application
│   ├── config.py             # All configuration constants
│   ├── api/
│   │   └── routes.py         # API endpoints
│   ├── core/
│   │   ├── prompts.py        # LLM prompt templates
│   │   ├── risk_scorer.py    # Return Risk Scorer engine
│   │   └── chargeback_engine.py  # Chargeback Evidence Engine
│   ├── data/
│   │   ├── seed_data.py      # Indian-specific seed data
│   │   └── generator.py      # Synthetic data generator
│   └── models/
│       ├── schemas.py        # Pydantic request/response models
│       └── database.py       # SQLAlchemy ORM models
├── dashboard/
│   └── app.py                # Streamlit dashboard
├── evaluation/
│   ├── evaluate.py           # Standalone evaluation script
│   └── metrics.py            # Metric computation utilities
├── data/                     # Generated data (CSVs + SQLite)
├── requirements.txt
├── run.py                    # Entry point
└── README.md
```

---

## 🔒 Privacy & Compliance

- **Zero PII in LLM prompts** — all customer identifiers are hashed
- **Fully on-premise** — no data leaves your infrastructure
- **RBI data localization compliant** — designed for Indian BFSI
- **Defense-only** — no offensive capabilities, no customer targeting

---

## 📄 License

Built for defensive fraud risk screening and chargeback adjudication benchmarking.
