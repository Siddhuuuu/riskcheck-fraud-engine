# RiskCheck — Real-Time Fraud Screening & Grounded Chargeback Defense

> **Sub-10ms causal ML on the checkout hot path. Circuit-breaker-protected LLM adjudication for gray-zone disputes.**

RiskCheck is a two-stage, defense-only payment risk and chargeback adjudication service built around strict **online/offline feature parity**, **zero future-data leakage**, **probability calibration**, and **verifiable LLM groundedness**.

---

## System Architecture

```text
Incoming Checkout / Dispute Event
               │
               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 1 — SYNCHRONOUS HOT PATH (Stage 1 P50 = 6.1 ms, P99 = 10.3 ms)   │
│  1. CausalFeatureStore (RLock + deque + Welford online moments)         │
│     • 1h / 24h / 7d / 30d rolling customer velocity (query-before-write)│
│     • Expanding spend z-score & spike ratio vs. personal baseline       │
│     • Device & IP entity-ring fan-out (distinct users prior to `t`)     │
│  2. Calibrated Ensemble (GPU-trained XGBoost + LightGBM + Platt Scaling)│
│  3. Exact TreeSHAP Feature Attribution (`pred_contribs=True`)           │
└──────────────┬─────────────────────────┬────────────────────────────────┘
               │                         │
   Clear Pass (<0.25)          Gray Zone [0.25, 0.70] / Chargeback Dispute
   or Clear Block (>0.70)                │
               │                         ▼
               │         ┌────────────────────────────────────────────────┐
               │         │ STAGE 2 — BOUNDED COLD PATH (Circuit-Protected)│
               │         │ • LLMGateway (Ollama local / OpenAI-compat API)│
               │         │ • 3-State Circuit Breaker (CLOSED/OPEN/HALF)   │
               │         │ • Untrusted-input XML prompt sandboxing        │
               │         │ • Deterministic Zero-Fabrication Groundedness  │
               │         │   Verifier (blocks hallucinated OTP/tracking)  │
               └─────────┴───────────────────────┬────────────────────────┘
                                                 ▼
                           FastAPI Async REST Service (SQLite WAL + Background Audit)
```

### Core Engineering Guarantees
1. **Zero Future-Data Leakage (Tested Invariant)**: Third-party precomputed target/frequency columns (`card1_historical_fraud_rate`, `email_historical_fraud_rate`, etc.) are explicitly stripped before training. All rolling velocity windows, entity ring counts, and Bayesian category encodings execute strictly causally over 4-way chronological Out-Of-Time splits (`65% Train / 10% Early-Stop / 10% Calibration / 15% Unseen Future Test`).
2. **Online / Offline Parity**: `CausalFeatureStore` (online) and vectorized `np.searchsorted` / Welford transforms (offline) follow identical query-before-write definitions, verified by automated parity tests.
3. **Graceful Degradation & Hallucination Blocking**: `LLMGateway` trips `OPEN` after consecutive failures and fails over in `< 1 ms`. Any LLM-drafted chargeback letter asserting missing OTP, tracking, carrier confirmation, or fabricated IPv4 addresses is automatically rejected in favor of a deterministic grounded template.

---

## Verified Out-Of-Time Benchmarks (Zero Leakage)

All models are trained with GPU-accelerated `XGBoost (CUDA)` + `LightGBM` + monotonic `Platt Scaling` under strict False Positive Rate budgets and evaluated strictly on **unseen future transactions** (no random splits).

### 1. IEEE-CIS Real E-Commerce Transactions (`590,540` txns, `3.50%` fraud)
*Chronological Split: `383,851` train / `59,054` early-stop / `59,054` calibration / `88,581` OOT test (FPR cap ≤ 5%)*

| Model Tier | AUROC | PR-AUC | Brier Loss | Recall @ 1% FPR | Precision | Recall | Net Business EV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic Rules | 0.5597 | 0.0443 | 0.1436 | 1.69% | 0.079 | 0.046 | \$16,198 |
| Logistic Regression | 0.8072 | 0.1279 | 0.2028 | 1.78% | 0.170 | 0.372 | \$81,866 |
| XGBoost (CUDA) | 0.8934 | 0.4963 | 0.0430 | 41.39% | 0.282 | 0.624 | \$227,135 |
| LightGBM | 0.8995 | 0.4993 | 0.0381 | **42.07%** | 0.282 | 0.615 | \$227,409 |
| **Calibrated Ensemble** | **0.8996** | **0.5017** | **0.0230** | 41.91% | 0.282 | 0.626 | **\$232,170** |

**Multi-Tier Production Operating Policies (`Calibrated Ensemble` on `88,581` OOT test txns)**:
- **Auto-Block Tier (`t=38%`, `FPR=0.59%`)**: **Precision `69.6%`**, Recall `37.8%`, Net EV `+$117,053`
- **Step-Up 3DS/OTP Tier (`t=22%`, `FPR=1.75%`)**: **Precision `49.3%`**, Recall `47.2%`, Net EV `+$166,004`
- **Soft Review / Max-EV Tier (`t=10%`, `FPR=5.76%`)**: **Precision `28.2%`**, Recall `62.6%`, Net EV `+$232,170`

> **Key result**: **25× higher Recall@1%FPR** (`41.91%` vs `1.69%`), **14.3× higher Net Expected Value** (`$232K` vs `$16K`), and **6× lower Brier calibration loss** (`0.0230` vs `0.1436`) vs. rule heuristics, with strictly causal Ordered Target Encoding.

![IEEE-CIS Benchmark](data/ieee_cis_benchmark.png)

---

### 2. ULB European Credit Card Fraud (`284,807` real txns, `0.173%` extreme imbalance)
*Chronological Split: `185,124` train / `28,481` early-stop / `28,480` calibration / `42,722` OOT test (FPR cap ≤ 1%)*

| Model Tier | AUROC | PR-AUC | Brier Loss | Recall @ 1% FPR | Precision | Recall | Net Business EV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic Rules | 0.9049 | 0.0251 | 0.0413 | 0.00% | 0.000 | 0.000 | \$0 |
| Logistic Regression | 0.9771 | 0.7681 | 0.0261 | 80.77% | 0.339 | 0.788 | \$880 |
| XGBoost (CUDA) | 0.9720 | 0.7668 | 0.0006 | 82.69% | 0.765 | 0.750 | \$2,327 |
| LightGBM | 0.9707 | 0.7290 | 0.0006 | 80.77% | 0.726 | 0.712 | \$2,367 |
| **Calibrated Ensemble** | **0.9720** | **0.7681** | **0.0004** | **82.69%** | **0.709** | **0.750** | **\$2,321** |

> **Why PR-AUC matters**: At 0.17% fraud prevalence, heuristic rules achieve `0.9049` AUROC while having `0.0251` PR-AUC and `0.0%` recall under a 1% FPR SLA — demonstrating why risk systems must track PR-AUC and Recall@1%FPR instead of AUROC alone.

![CreditCard Benchmark](data/creditcard_benchmark.png)

---

### 3. Semantic Checkout & Abuse-Ring Simulation (`25,000` chronological txns) + Live OOT Serving

| Evaluation Target | AUROC | PR-AUC | Brier Loss | Precision | Recall | FPR | Net Impact |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25k Checkout Auto-Block (`t=78%`) | 0.8687 | 0.7763 | 0.0840 | **0.989** | 0.477 | **0.0013** | +₹6,585,444 |
| 25k Checkout Step-Up (`t=62%`) | 0.8687 | 0.7763 | 0.0840 | **0.886** | 0.538 | 0.0169 | +₹7,744,969 |
| 25k Checkout Max-EV (`t=37%`) | 0.8687 | 0.7763 | 0.0840 | 0.721 | 0.645 | 0.0611 | +₹9,418,153 |
| Live API DB OOT (`POST /api/evaluate`, 2k test) | 0.8801 | 0.7809 | 0.07529 | 0.8333 | 0.6077 | 0.0269 | +₹343,200 |

### 4. Latency & Throughput Telemetry
Measured via `scripts/load_test.py` (`400` concurrent `POST /api/score` requests at concurrency `16`) and `POST /api/evaluate` (`2,000` sequential scored orders):
- **Stage 1 ML + TreeSHAP Latency (in-eval `2,000` txns)**: **P50 = `6.09 ms`** | **P95 = `8.18 ms`** | **P99 = `10.30 ms`**
- **Concurrent HTTP Load Test (`N=400`, `C=16`)**: **59.52 req/sec** (`0` errors, single-worker Uvicorn + SQLite WAL, **2.7× speedup** over unoptimized baseline after removing per-request DataFrame construction, capping OpenMP `nthread=1`, and moving audit writes to `BackgroundTasks`)

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build interactive Web Console (React + TypeScript + Tailwind + Framer Motion)
cd frontend && npm install && npm run build && cd ..

# 3. Run automated test suite (leakage invariants, circuit breaker, groundedness, API contracts)
pytest -v tests/

# 4. Start FastAPI service + Web Console on port 8000
python run.py api
# Web Console: http://127.0.0.1:8000/ui | OpenAPI docs: http://127.0.0.1:8000/docs

# Optional UI hot-reload dev mode (proxies /api -> :8000):
python run.py ui

# 4. Seed chronological data & run OOT test evaluation via CLI
python run.py generate
python run.py evaluate 50

# 5. Run concurrent HTTP load test
python scripts/load_test.py --requests 400 --concurrency 16

# 6. Run leak-free evaluation on any external CSV / Parquet dataset
python evaluate_external.py --file path/to/your_fraud_dataset.csv
```

### Reproducing the Full GPU / CPU Benchmark Pipeline
Place `ieee_cis.parquet` and `creditcard.csv` under `data/` (gitignored), then run:
```bash
python scripts/train_pipeline.py
```

### Cloud Deployment (Free Tier: Render + Vercel)
1. **Backend on Render (Native Python Free Tier):**
   * Connect this GitHub repo as a Web Service (auto-configured via `render.yaml` using slim `requirements-prod.txt` + `xgboost-cpu`).
   * Enter your `LLM_API_KEY` when Render prompts for secret env vars.
   * Fresh containers automatically seed SQLite and warm `CausalFeatureStore` on startup (`AUTO_SEED_ON_EMPTY=1`).
2. **Frontend on Vercel:**
   * Import the GitHub repo in Vercel with **Root Directory** set to `frontend`.
   * Add `VITE_API_URL=https://<your-render-service>.onrender.com` in Vercel Environment Variables.

### Docker Deployment
```bash
docker build -t riskcheck-api .
docker run -p 8000:8000 riskcheck-api
```

---

## Project Structure

```text
riskcheck/
├── app/
│   ├── main.py                      # FastAPI lifespan startup (DB WAL, bundle load, FeatureStore warmup)
│   ├── config.py                    # Typed thresholds, cascade bounds, LLM & circuit breaker config
│   ├── api/routes.py                # Non-blocking async REST routes + single-JOIN queries
│   ├── core/
│   │   ├── feature_store.py         # Thread-safe CausalFeatureStore (rolling velocity + ring fan-out)
│   │   ├── llm_client.py            # Unified Ollama / OpenAI-compat LLMGateway + 3-state CircuitBreaker
│   │   ├── risk_scorer.py           # Two-stage cascade scorer + scalar O(1) feature parity
│   │   ├── chargeback_engine.py     # Evidence mapper + zero-fabrication groundedness verifier
│   │   └── prompts.py               # Delimiter-sandboxed LLM prompt templates
│   ├── ml/
│   │   ├── datasets.py              # Leakage sanitizer + 4-way chronological OOT splitters
│   │   ├── features.py              # O(N log N) vectorized causal aggregations + train-only encoders
│   │   ├── trainer.py               # GPU XGBoost + LightGBM + Platt scaling + TreeSHAP bundle
│   │   └── evaluator.py             # AUROC, PR-AUC, Brier, Recall@FPR, EV curve & diagnostic plots
│   ├── data/                        # Chronological checkout & abuse-ring simulator
│   └── models/                      # SQLite WAL engine + Pydantic v2 API contracts
├── scripts/
│   ├── train_pipeline.py            # End-to-end 3-dataset GPU training & ablation runner
│   └── load_test.py                 # Concurrent async HTTP throughput & P99 latency harness
├── tests/                           # 22 unit & integration tests (zero-leakage, parity, breaker, API)
├── frontend/                        # React + TypeScript + Framer Motion + Lucide Web Console (Vercel-ready)
├── artifacts/                       # Trained checkout ML bundle, benchmark JSON, OpenAPI & demo snapshot
├── dashboard/app.py                 # Streamlit reference UI
├── Dockerfile
└── .github/workflows/ci.yml
```

Built for defensive fraud risk screening and grounded chargeback adjudication.
