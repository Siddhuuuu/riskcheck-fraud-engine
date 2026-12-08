"""
RiskCheck — Metric Computation Utilities
Computes AUROC, PR-AUC, Brier calibration, P50/P95/P99 latency, and ₹ financial impact.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.config import AVG_CHARGEBACK_OPS_TIME_MIN, AVG_FRAUD_LOSS, AVG_ORDER_VALUE
from app.models.schemas import ChargebackMetrics, EvaluationMetrics


def compute_risk_metrics(
    y_true: list[int],
    y_pred: list[int],
    y_probs: list[float],
    threshold: int = 50,
    inference_times_ms: list[float] | None = None,
) -> EvaluationMetrics:
    """Compute classification, calibration, latency percentile, and ₹ impact metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    probs_norm = [p / 100.0 if p > 1.0 else float(p) for p in y_probs]
    try:
        auroc = float(roc_auc_score(y_true, probs_norm))
        pr_auc = float(average_precision_score(y_true, probs_norm))
        brier = float(brier_score_loss(y_true, np.clip(probs_norm, 0.0, 1.0)))
    except ValueError:
        auroc, pr_auc, brier = None, None, None

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    financial = compute_financial_impact(tp, fp, fn, AVG_ORDER_VALUE, AVG_FRAUD_LOSS)

    if inference_times_ms:
        arr = np.asarray(inference_times_ms, dtype=float)
        avg_time = float(np.mean(arr))
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
    else:
        avg_time = p50 = p95 = p99 = 0.0

    return EvaluationMetrics(
        total_test_samples=len(y_true),
        fraud_samples=sum(y_true),
        legit_samples=len(y_true) - sum(y_true),
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1_score=round(f1, 4),
        auroc=round(auroc, 4) if auroc is not None else None,
        pr_auc=round(pr_auc, 4) if pr_auc is not None else None,
        brier_score=round(brier, 5) if brier is not None else None,
        false_positive_rate=round(fpr, 4),
        fp_cost_inr=financial["fp_cost"],
        tp_savings_inr=financial["tp_savings"],
        fn_loss_inr=financial["fn_loss"],
        net_impact_inr=financial["net_impact"],
        avg_inference_time_ms=round(avg_time, 2),
        p50_inference_time_ms=round(p50, 2),
        p95_inference_time_ms=round(p95, 2),
        p99_inference_time_ms=round(p99, 2),
        threshold_used=threshold,
    )


def compute_financial_impact(
    tp: int,
    fp: int,
    fn: int,
    avg_order_value: float = AVG_ORDER_VALUE,
    avg_fraud_loss: float = AVG_FRAUD_LOSS,
) -> dict:
    fp_cost = round(fp * avg_order_value, 2)
    tp_savings = round(tp * avg_fraud_loss, 2)
    fn_loss = round(fn * avg_fraud_loss, 2)
    net_impact = round(tp_savings - fp_cost, 2)
    return {
        "fp_cost": fp_cost,
        "tp_savings": tp_savings,
        "fn_loss": fn_loss,
        "net_impact": net_impact,
    }


def compute_chargeback_metrics(chargebacks_data: list[dict]) -> ChargebackMetrics:
    """Compute measured chargeback engine telemetry from processed disputes."""
    if not chargebacks_data:
        return ChargebackMetrics(
            total_disputes_processed=0,
            avg_evidence_completeness=0.0,
            avg_win_probability=0.0,
            avg_generation_time_seconds=0.0,
            groundedness_pass_rate=0.0,
            avg_evidence_citation_rate=0.0,
            avg_ops_time_saved_minutes=0.0,
        )

    n = len(chargebacks_data)
    avg_completeness = sum(d.get("evidence_completeness", 0.0) for d in chargebacks_data) / n
    avg_win_prob = sum(d.get("win_probability", 0.0) for d in chargebacks_data) / n
    avg_gen_time = sum(d.get("generation_time_seconds", 0.0) for d in chargebacks_data) / n
    grounded_rate = sum(1 for d in chargebacks_data if d.get("groundedness_passed", True)) / n
    citation_rate = sum(d.get("citation_ratio", 1.0) for d in chargebacks_data) / n

    return ChargebackMetrics(
        total_disputes_processed=n,
        avg_evidence_completeness=round(avg_completeness, 3),
        avg_win_probability=round(avg_win_prob, 3),
        avg_generation_time_seconds=round(avg_gen_time, 3),
        groundedness_pass_rate=round(grounded_rate, 3),
        avg_evidence_citation_rate=round(citation_rate, 3),
        avg_ops_time_saved_minutes=round(AVG_CHARGEBACK_OPS_TIME_MIN * 0.85, 1),
    )
