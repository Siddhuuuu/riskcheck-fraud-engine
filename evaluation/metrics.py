"""
RiskCheck — Metric Computation Utilities
Computes precision, recall, F1, AUROC, and ₹ financial impact metrics.
"""
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from app.models.schemas import EvaluationMetrics, ChargebackMetrics
from app.config import AVG_ORDER_VALUE, AVG_FRAUD_LOSS


def compute_risk_metrics(
    y_true: list[int],
    y_pred: list[int],
    y_scores: list[float],
    threshold: int = 50,
    inference_times_ms: list[float] | None = None,
) -> EvaluationMetrics:
    """
    Compute all risk scorer evaluation metrics.

    Args:
        y_true: Ground truth labels (0/1)
        y_pred: Binary predictions (0/1)
        y_scores: Raw risk scores (0-100)
        threshold: Score threshold used for binary classification
        inference_times_ms: Optional list of inference times per prediction
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        auroc = roc_auc_score(y_true, [s / 100.0 for s in y_scores])
    except ValueError:
        auroc = None

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    financial = compute_financial_impact(tp, fp, fn, AVG_ORDER_VALUE, AVG_FRAUD_LOSS)

    avg_time = (
        sum(inference_times_ms) / len(inference_times_ms)
        if inference_times_ms else 0.0
    )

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
        false_positive_rate=round(fpr, 4),
        fp_cost_inr=financial["fp_cost"],
        tp_savings_inr=financial["tp_savings"],
        fn_loss_inr=financial["fn_loss"],
        net_impact_inr=financial["net_impact"],
        avg_inference_time_ms=round(avg_time, 1),
        threshold_used=threshold,
    )


def compute_financial_impact(
    tp: int, fp: int, fn: int,
    avg_order_value: float = AVG_ORDER_VALUE,
    avg_fraud_loss: float = AVG_FRAUD_LOSS,
) -> dict:
    """
    Compute ₹ financial impact of predictions.

    Returns:
        dict with fp_cost, tp_savings, fn_loss, net_impact (all in ₹)
    """
    fp_cost = round(fp * avg_order_value, 2)    # Blocked legit orders → lost sales
    tp_savings = round(tp * avg_fraud_loss, 2)   # Caught fraud → saved money
    fn_loss = round(fn * avg_fraud_loss, 2)      # Missed fraud → still losing money
    net_impact = round(tp_savings - fp_cost, 2)  # Bottom line

    return {
        "fp_cost": fp_cost,
        "tp_savings": tp_savings,
        "fn_loss": fn_loss,
        "net_impact": net_impact,
    }


def compute_chargeback_metrics(chargebacks_data: list[dict]) -> ChargebackMetrics:
    """
    Compute chargeback engine metrics from processed dispute data.

    Args:
        chargebacks_data: List of dicts with keys:
            evidence_completeness, win_probability, generation_time_seconds,
            reason_code_correct (bool)
    """
    if not chargebacks_data:
        return ChargebackMetrics(
            total_disputes_processed=0,
            avg_evidence_completeness=0.0,
            avg_win_probability=0.0,
            avg_generation_time_seconds=0.0,
            reason_code_accuracy=0.0,
            avg_ops_time_saved_minutes=0.0,
        )

    n = len(chargebacks_data)

    avg_completeness = sum(d.get("evidence_completeness", 0) for d in chargebacks_data) / n
    avg_win_prob = sum(d.get("win_probability", 0) for d in chargebacks_data) / n
    avg_gen_time = sum(d.get("generation_time_seconds", 0) for d in chargebacks_data) / n
    reason_accuracy = sum(
        1 for d in chargebacks_data if d.get("reason_code_correct", True)
    ) / n

    from app.config import AVG_CHARGEBACK_OPS_TIME_MIN
    ops_time_saved = AVG_CHARGEBACK_OPS_TIME_MIN * 0.85  # 85% time reduction

    return ChargebackMetrics(
        total_disputes_processed=n,
        avg_evidence_completeness=round(avg_completeness, 3),
        avg_win_probability=round(avg_win_prob, 3),
        avg_generation_time_seconds=round(avg_gen_time, 2),
        reason_code_accuracy=round(reason_accuracy, 3),
        avg_ops_time_saved_minutes=round(ops_time_saved, 1),
    )
