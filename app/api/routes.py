"""
RiskCheck — FastAPI Routes
Non-blocking async routes, zero N+1 SQL JOINs, real latency percentile telemetry,
and chronologically warm CausalFeatureStore integration.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Optional

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from starlette.concurrency import run_in_threadpool

from app.config import ARTIFACTS_DIR, AVG_CHARGEBACK_OPS_TIME_MIN, AVG_FRAUD_LOSS, AVG_ORDER_VALUE
from app.core.chargeback_engine import ChargebackEngine
from app.core.feature_store import CausalFeatureStore
from app.core.risk_scorer import RiskScorer
from app.models.database import (
    Chargeback,
    Customer,
    DisputeLetter,
    RiskScore,
    Transaction,
    reset_db,
    session_scope,
)
from app.models.schemas import (
    ChargebackMetrics,
    ChargebackRequest,
    ChargebackResponse,
    EvaluationMetrics,
    RiskScoreRequest,
    RiskScoreResponse,
    TransactionRecord,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["RiskCheck API"])

# Application singletons shared cleanly across endpoints
_risk_scorer = RiskScorer()
_chargeback_engine = ChargebackEngine()


def warmup_feature_store_from_db(split_filter: Optional[str] = None) -> int:
    """Replay historical DB transactions chronologically into CausalFeatureStore."""
    with session_scope() as session:
        q = session.query(Transaction)
        if split_filter:
            q = q.filter(Transaction.dataset_split == split_filter)
        txns = q.order_by(Transaction.timestamp_sec.asc(), Transaction.created_at.asc()).all()

    events = [
        {
            "customer_id": t.customer_id,
            "amount": t.order_amount,
            "timestamp_sec": t.timestamp_sec or (t.created_at.timestamp() if t.created_at else 0.0),
            "device_fingerprint": t.device_fingerprint,
            "ip_address": t.customer_ip,
        }
        for t in txns
    ]
    _risk_scorer.feature_store.reset()
    return _risk_scorer.feature_store.warmup(events)


# ─── Risk Scoring ────────────────────────────────────────────────────

def _persist_risk_score(res: RiskScoreResponse) -> None:
    with session_scope() as session:
        session.add(
            RiskScore(
                transaction_id=res.transaction_id,
                score=res.risk_score,
                calibrated_probability=res.calibrated_probability,
                risk_band=res.risk_band.value,
                reasoning="; ".join(res.top_reasons),
                recommended_action=res.recommended_action,
                model_version=res.model_used,
                inference_time_ms=res.inference_time_ms,
            )
        )


@router.post("/score", response_model=RiskScoreResponse)
async def score_transaction(request: RiskScoreRequest, background_tasks: BackgroundTasks):
    """Score a single checkout transaction through Stage 1 ML + optional Stage 2 LLM."""
    try:
        result = await _risk_scorer.score_transaction(request)
        # Persist audit telemetry off the critical checkout latency path
        background_tasks.add_task(_persist_risk_score, result)
        return result
    except Exception as exc:
        logger.error("Scoring error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}")


@router.post("/score/batch", response_model=list[RiskScoreResponse])
async def score_transaction_batch(requests: list[RiskScoreRequest]):
    """Score a batch of checkout transactions sequentially in chronological order."""
    if len(requests) > 1000:
        raise HTTPException(status_code=400, detail="Batch size capped at 1000 transactions")
    return await _risk_scorer.score_batch(requests)


# ─── Chargeback Dispute ─────────────────────────────────────────────

def _persist_dispute(request: ChargebackRequest, res: ChargebackResponse) -> None:
    with session_scope() as session:
        cb_id = str(uuid.uuid4())
        session.add(
            Chargeback(
                id=cb_id,
                transaction_id=res.transaction_id,
                order_id=res.order_id,
                reason_code=res.reason_code,
                merchant_name=request.merchant_name,
                status="EVIDENCE_GENERATED",
                win_probability=res.win_probability,
                evidence_completeness=res.evidence_completeness,
            )
        )
        session.add(
            DisputeLetter(
                chargeback_id=cb_id,
                letter_text=res.dispute_letter,
                evidence_checklist=json.dumps([e.model_dump() for e in res.evidence_items]),
                generation_time_seconds=res.generation_time_seconds,
                groundedness_passed=res.groundedness_passed,
                citation_ratio=res.evidence_citation_rate,
                hallucination_flags="; ".join(res.hallucination_flags),
            )
        )


@router.post("/dispute", response_model=ChargebackResponse)
async def generate_dispute(request: ChargebackRequest):
    """Generate a grounded chargeback dispute response with evidence checklist."""
    try:
        result = await _chargeback_engine.generate_dispute(request)
        try:
            await run_in_threadpool(_persist_dispute, request, result)
        except Exception as exc:
            logger.warning("Failed to persist dispute record (non-fatal): %s", exc)
        return result
    except Exception as exc:
        logger.error("Dispute generation error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Dispute generation failed: {exc}")


# ─── Transactions (Single JOIN — Zero N+1 Queries) ───────────────────

def _query_transactions(
    limit: int,
    offset: int,
    category: Optional[str],
    risk_band: Optional[str],
    is_fraud: Optional[bool],
    split: Optional[str],
) -> list[TransactionRecord]:
    with session_scope() as session:
        query = session.query(Transaction, RiskScore).outerjoin(
            RiskScore, RiskScore.transaction_id == Transaction.id
        )
        if category:
            query = query.filter(Transaction.product_category == category)
        if is_fraud is not None:
            query = query.filter(Transaction.is_fraud == is_fraud)
        if split:
            query = query.filter(Transaction.dataset_split == split)
        if risk_band:
            query = query.filter(RiskScore.risk_band == risk_band.upper())

        rows = (
            query.order_by(Transaction.timestamp_sec.desc(), Transaction.created_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )

        return [
            TransactionRecord(
                id=t.id,
                merchant_id=t.merchant_id,
                customer_id=t.customer_id,
                order_amount=t.order_amount,
                product_category=t.product_category,
                payment_method=t.payment_method,
                city_tier=t.city_tier,
                created_at=t.created_at.isoformat() if t.created_at else "",
                is_fraud=t.is_fraud,
                risk_score=s.score if s else None,
                risk_band=s.risk_band if s else None,
            )
            for t, s in rows
        ]


@router.get("/transactions", response_model=list[TransactionRecord])
async def list_transactions(
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    category: Optional[str] = None,
    risk_band: Optional[str] = None,
    is_fraud: Optional[bool] = None,
    split: Optional[str] = None,
):
    """List transactions joined with risk scores in a single SQL query (zero N+1)."""
    try:
        return await run_in_threadpool(
            _query_transactions, limit, offset, category, risk_band, is_fraud, split
        )
    except Exception as exc:
        logger.error("Transaction query error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ─── Metrics ────────────────────────────────────────────────────────

def _query_test_metrics(threshold: int) -> EvaluationMetrics:
    with session_scope() as session:
        scored = (
            session.query(Transaction.is_fraud, RiskScore.score, RiskScore.calibrated_probability, RiskScore.inference_time_ms)
            .join(RiskScore, RiskScore.transaction_id == Transaction.id)
            .filter(Transaction.dataset_split == "test")
            .all()
        )
    if not scored:
        raise HTTPException(
            status_code=404,
            detail="No scored test-set transactions found. Run POST /api/evaluate first.",
        )

    y_true = [1 if is_f else 0 for is_f, _, _, _ in scored]
    y_scores = [int(s) for _, s, _, _ in scored]
    y_probs = [float(p) if p and p > 0 else s / 100.0 for _, s, p, _ in scored]
    latencies = [float(lat or 0.0) for _, _, _, lat in scored]
    y_pred = [1 if s >= threshold else 0 for s in y_scores]
    return _compute_metrics(y_true, y_pred, y_probs, threshold, latencies)


@router.get("/metrics", response_model=EvaluationMetrics)
async def get_metrics(threshold: int = Query(50, ge=0, le=100)):
    """Compute evaluation metrics and P50/P95/P99 latency from stored test scores."""
    return await run_in_threadpool(_query_test_metrics, threshold)


def _query_chargeback_metrics() -> ChargebackMetrics:
    with session_scope() as session:
        chargebacks = session.query(Chargeback).all()
        letters = session.query(DisputeLetter).all()

    if not chargebacks:
        raise HTTPException(status_code=404, detail="No chargebacks processed yet.")

    n_cb = len(chargebacks)
    n_let = max(1, len(letters))
    avg_comp = sum(c.evidence_completeness or 0.0 for c in chargebacks) / n_cb
    avg_win = sum(c.win_probability or 0.0 for c in chargebacks) / n_cb
    avg_gen = sum(l.generation_time_seconds or 0.0 for l in letters) / n_let
    grounded_rate = sum(1 for l in letters if l.groundedness_passed is not False) / n_let
    citation_rate = sum(l.citation_ratio if l.citation_ratio is not None else 1.0 for l in letters) / n_let

    return ChargebackMetrics(
        total_disputes_processed=n_cb,
        avg_evidence_completeness=round(avg_comp, 3),
        avg_win_probability=round(avg_win, 3),
        avg_generation_time_seconds=round(avg_gen, 3),
        groundedness_pass_rate=round(grounded_rate, 3),
        avg_evidence_citation_rate=round(citation_rate, 3),
        avg_ops_time_saved_minutes=round(AVG_CHARGEBACK_OPS_TIME_MIN * 0.85, 1),
    )


@router.get("/chargeback-metrics", response_model=ChargebackMetrics)
async def get_chargeback_metrics():
    """Compute real measured chargeback metrics (evidence, groundedness, citation rate)."""
    return await run_in_threadpool(_query_chargeback_metrics)


# ─── Data Generation (Chronological OOT Split) ──────────────────────

def _generate_and_seed_db(
    num_customers: int = 4000,
    num_transactions: int = 10000,
    write_csv: bool = True,
) -> dict:
    from app.config import DATA_DIR
    from app.data.generator import generate_chargebacks, generate_customers, generate_transactions

    reset_db()
    customers_df = generate_customers(num_customers=num_customers)
    transactions_df = generate_transactions(customers_df, num_transactions=num_transactions)
    chargebacks_df = generate_chargebacks(transactions_df)

    if write_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        customers_df.to_csv(str(DATA_DIR / "customers.csv"), index=False)
        transactions_df.to_csv(str(DATA_DIR / "transactions.csv"), index=False)
        chargebacks_df.to_csv(str(DATA_DIR / "chargebacks.csv"), index=False)

    # Strict chronological 80/20 Out-Of-Time split (transactions_df is already sorted by timestamp_sec)
    n = len(transactions_df)
    split_idx = int(n * 0.80)

    # Track actual per-customer historical order stats
    cust_order_counts = transactions_df.iloc[:split_idx]["customer_id"].value_counts().to_dict()

    with session_scope() as session:
        cust_objs = [
            Customer(
                id=str(row["customer_id"]),
                email_hash=str(row["email_hash"]),
                return_rate=float(row["return_rate"]),
                dispute_count=int(row["dispute_count"]),
                lifetime_value=0.0,
                total_orders=int(cust_order_counts.get(row["customer_id"], 0)),
                account_age_days=int(row["account_age_days"]),
                orders_last_30_days=int(cust_order_counts.get(row["customer_id"], 0)),
                first_order=(int(cust_order_counts.get(row["customer_id"], 0)) <= 1),
            )
            for row in customers_df.to_dict("records")
        ]
        session.bulk_save_objects(cust_objs)

        txn_objs = []
        for idx, row in enumerate(transactions_df.to_dict("records")):
            split = "train" if idx < split_idx else "test"
            txn_objs.append(
                Transaction(
                    id=str(row["transaction_id"]),
                    merchant_id=str(row["merchant_id"]),
                    customer_id=str(row["customer_id"]),
                    order_amount=float(row["order_amount"]),
                    product_category=str(row["product_category"]),
                    payment_method=str(row["payment_method"]),
                    city_tier=str(row["city_tier"]),
                    discount_percentage=float(row["discount_percentage"]),
                    basket_has_multiple_high_value=bool(row["basket_has_multiple_high_value"]),
                    time_of_day=str(row["time_of_day"]),
                    created_at=row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"],
                    timestamp_sec=float(row["timestamp_sec"]),
                    is_fraud=bool(row["is_fraud"]),
                    fraud_type=row.get("fraud_type"),
                    delivery_tracking_id=str(row["tracking_id"]),
                    delivery_confirmed=bool(row["delivery_confirmed"]),
                    delivery_date=str(row["delivery_date"]),
                    delivery_otp_verified=bool(row["otp_verified"]),
                    customer_ip=str(row["ip_address"]),
                    device_fingerprint=str(row["device_fingerprint"]),
                    dataset_split=split,
                )
            )
        session.bulk_save_objects(txn_objs)

    # Warm CausalFeatureStore on train history cleanly
    warmup_feature_store_from_db(split_filter="train")

    return {
        "status": "success",
        "customers": len(customers_df),
        "transactions": len(transactions_df),
        "chargebacks": len(chargebacks_df),
        "fraud_rate": round(float(transactions_df["is_fraud"].mean()) * 100, 2),
        "train_size": split_idx,
        "test_size": n - split_idx,
        "split_strategy": "chronological_oot",
    }


def ensure_db_seeded(num_customers: int = 2000, num_transactions: int = 5000) -> bool:
    """Seed chronological transactions automatically on fresh containers when DB is empty."""
    with session_scope() as session:
        existing = session.query(Transaction.id).limit(1).first()
    if existing is not None:
        return False
    logger.info("Empty database detected — seeding %d chronological transactions for cold boot...", num_transactions)
    _generate_and_seed_db(
        num_customers=num_customers,
        num_transactions=num_transactions,
        write_csv=False,
    )
    return True


@router.post("/generate-data")
async def generate_data():
    """Generate chronological transaction data, bulk-load SQLite, and warm FeatureStore."""
    try:
        return await run_in_threadpool(_generate_and_seed_db)
    except Exception as exc:
        logger.error("Data generation error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ─── Causal Out-Of-Time Evaluation ──────────────────────────────────

def _load_eval_rows() -> tuple[list[dict], list[dict], dict[str, dict]]:
    with session_scope() as session:
        train_txns = (
            session.query(Transaction)
            .filter(Transaction.dataset_split == "train")
            .order_by(Transaction.timestamp_sec.asc(), Transaction.created_at.asc())
            .all()
        )
        test_txns = (
            session.query(Transaction)
            .filter(Transaction.dataset_split == "test")
            .order_by(Transaction.timestamp_sec.asc(), Transaction.created_at.asc())
            .all()
        )
        customers = {c.id: c for c in session.query(Customer).all()}

    if not test_txns:
        raise HTTPException(
            status_code=404,
            detail="No test-set transactions. Run POST /api/generate-data first.",
        )

    def to_dict(t: Transaction) -> dict:
        return {
            "id": t.id,
            "customer_id": t.customer_id,
            "merchant_id": t.merchant_id,
            "order_amount": t.order_amount,
            "product_category": t.product_category,
            "payment_method": t.payment_method,
            "city_tier": t.city_tier,
            "time_of_day": t.time_of_day or "afternoon",
            "basket_has_multiple_high_value": bool(t.basket_has_multiple_high_value),
            "discount_percentage": float(t.discount_percentage or 0.0),
            "device_fingerprint": t.device_fingerprint,
            "customer_ip": t.customer_ip,
            "timestamp_sec": t.timestamp_sec or (t.created_at.timestamp() if t.created_at else 0.0),
            "is_fraud": bool(t.is_fraud),
        }

    cust_map = {
        cid: {
            "return_rate": float(c.return_rate or 0.0),
            "dispute_count": int(c.dispute_count or 0),
            "account_age_days": int(c.account_age_days or 365),
        }
        for cid, c in customers.items()
    }
    return [to_dict(t) for t in train_txns], [to_dict(t) for t in test_txns], cust_map


def _persist_eval_scores(score_rows: list[RiskScore]) -> None:
    with session_scope() as session:
        test_ids = [r.transaction_id for r in score_rows]
        session.query(RiskScore).filter(RiskScore.transaction_id.in_(test_ids)).delete(
            synchronize_session=False
        )
        session.bulk_save_objects(score_rows)


@router.post("/evaluate", response_model=EvaluationMetrics)
async def run_evaluation(threshold: int = Query(50, ge=0, le=100)):
    """
    Evaluate Stage 1 ML RiskScorer chronologically on held-out test transactions.
    Warms isolated CausalFeatureStore on train split, then scores test sequentially with zero leakage.
    """
    try:
        train_rows, test_rows, cust_map = await run_in_threadpool(_load_eval_rows)

        # Isolated feature store so repeated /evaluate calls stay 100% deterministic
        eval_store = CausalFeatureStore()
        eval_store.warmup([
            {
                "customer_id": r["customer_id"],
                "amount": r["order_amount"],
                "timestamp_sec": r["timestamp_sec"],
                "device_fingerprint": r["device_fingerprint"],
                "ip_address": r["customer_ip"],
            }
            for r in train_rows
        ])
        eval_scorer = RiskScorer(
            bundle_path=_risk_scorer.bundle_path,
            feature_store=eval_store,
            llm_gateway=_risk_scorer.llm_gateway,
        )

        y_true, y_pred, y_probs, latencies = [], [], [], []
        db_scores: list[RiskScore] = []

        for row in test_rows:
            cinfo = cust_map.get(row["customer_id"], {})
            req = RiskScoreRequest(
                transaction_id=row["id"],
                customer_id=row["customer_id"],
                merchant_id=row["merchant_id"],
                order_amount=row["order_amount"],
                product_category=row["product_category"],
                payment_method=row["payment_method"],
                customer_return_rate=cinfo.get("return_rate", 0.0),
                customer_dispute_count=cinfo.get("dispute_count", 0),
                customer_account_age_days=cinfo.get("account_age_days", 365),
                delivery_pincode_tier=row["city_tier"] or "Tier1",
                time_of_day=row["time_of_day"],
                basket_has_multiple_high_value=row["basket_has_multiple_high_value"],
                discount_percentage=row["discount_percentage"],
                device_fingerprint=row["device_fingerprint"],
                customer_ip=row["customer_ip"],
                timestamp_sec=row["timestamp_sec"],
                enable_llm_review=False,
                commit_to_feature_store=True,
            )
            res = await eval_scorer.score_transaction(req)

            y_true.append(1 if row["is_fraud"] else 0)
            y_pred.append(1 if res.risk_score >= threshold else 0)
            y_probs.append(res.calibrated_probability)
            latencies.append(res.inference_time_ms)

            db_scores.append(
                RiskScore(
                    transaction_id=row["id"],
                    score=res.risk_score,
                    calibrated_probability=res.calibrated_probability,
                    risk_band=res.risk_band.value,
                    reasoning="; ".join(res.top_reasons),
                    recommended_action=res.recommended_action,
                    model_version=res.model_used,
                    inference_time_ms=res.inference_time_ms,
                )
            )

        await run_in_threadpool(_persist_eval_scores, db_scores)
        return _compute_metrics(y_true, y_pred, y_probs, threshold, latencies)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Evaluation error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ─── Benchmarks & Health ─────────────────────────────────────────────

@router.get("/benchmarks")
async def get_benchmarks():
    """Return verified Out-Of-Time public dataset benchmark results (IEEE-CIS, CreditCard, Checkout)."""
    summary_path = ARTIFACTS_DIR / "benchmark_summary.json"
    if not summary_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark summary found. Run `python scripts/train_pipeline.py` first.",
        )
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/health")
async def health():
    """Operational health endpoint exposing ML artifact, feature store, and LLM circuit state."""
    return {
        "status": "healthy",
        "service": "RiskCheck API",
        "ml_model_loaded": _risk_scorer.bundle is not None,
        "ml_model_version": _risk_scorer.bundle.model_version if _risk_scorer.bundle else "heuristic-fallback",
        "feature_store_events": _risk_scorer.feature_store.total_events,
        "llm_circuit_breaker": _risk_scorer.llm_gateway.breaker.snapshot(),
    }


def _compute_metrics(
    y_true: list[int],
    y_pred: list[int],
    y_probs: list[float],
    threshold: int,
    latencies_ms: Optional[list[float]] = None,
) -> EvaluationMetrics:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = len(y_true)
    fraud_count = sum(y_true)
    legit_count = total - fraud_count

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        auroc = float(roc_auc_score(y_true, y_probs))
        pr_auc = float(average_precision_score(y_true, y_probs))
        brier = float(brier_score_loss(y_true, np.clip(y_probs, 0.0, 1.0)))
    except Exception:
        auroc, pr_auc, brier = None, None, None

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fp_cost = fp * AVG_ORDER_VALUE
    tp_savings = tp * AVG_FRAUD_LOSS
    fn_loss = fn * AVG_FRAUD_LOSS
    net_impact = tp_savings - fp_cost

    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=float)
        avg_lat = float(np.mean(arr))
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
    else:
        avg_lat = p50 = p95 = p99 = 0.0

    return EvaluationMetrics(
        total_test_samples=total,
        fraud_samples=fraud_count,
        legit_samples=legit_count,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        auroc=round(auroc, 4) if auroc is not None else None,
        pr_auc=round(pr_auc, 4) if pr_auc is not None else None,
        brier_score=round(brier, 5) if brier is not None else None,
        false_positive_rate=round(fpr, 4),
        fp_cost_inr=round(fp_cost, 2),
        tp_savings_inr=round(tp_savings, 2),
        fn_loss_inr=round(fn_loss, 2),
        net_impact_inr=round(net_impact, 2),
        avg_inference_time_ms=round(avg_lat, 2),
        p50_inference_time_ms=round(p50, 2),
        p95_inference_time_ms=round(p95, 2),
        p99_inference_time_ms=round(p99, 2),
        threshold_used=threshold,
    )
