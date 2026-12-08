"""Quick evaluation on a sample of the test set to get fast metrics."""
import asyncio
import sys
import os
sys.path.insert(0, os.getcwd())

from app.models.database import get_session, Transaction, Customer, RiskScore, init_db
from app.models.schemas import RiskScoreRequest
from app.core.risk_scorer import RiskScorer

async def run_sample_eval(n_samples=100, threshold=50):
    init_db()
    session = get_session()

    test_txns = session.query(Transaction).filter(
        Transaction.dataset_split == "test"
    ).limit(n_samples).all()

    if not test_txns:
        print("No test transactions. Run generate-data first.")
        session.close()
        return

    print(f"Evaluating {len(test_txns)} test transactions (threshold={threshold})...")
    scorer = RiskScorer()

    y_true, y_pred, y_scores, times = [], [], [], []

    for i, txn in enumerate(test_txns):
        customer = session.query(Customer).filter(Customer.id == txn.customer_id).first()

        req = RiskScoreRequest(
            transaction_id=txn.id,
            order_amount=txn.order_amount,
            product_category=txn.product_category,
            payment_method=txn.payment_method,
            customer_return_rate=customer.return_rate if customer else 0.0,
            customer_dispute_count=customer.dispute_count if customer else 0,
            customer_account_age_days=customer.account_age_days if customer else 365,
            orders_last_30_days=0,
            first_order=customer.first_order if customer else False,
            delivery_pincode_tier=txn.city_tier or "Tier1",
            time_of_day=txn.time_of_day or "afternoon",
            basket_has_multiple_high_value=txn.basket_has_multiple_high_value or False,
            discount_percentage=txn.discount_percentage or 0.0,
        )

        result = await scorer.score_transaction(req)

        y_true.append(1 if txn.is_fraud else 0)
        y_pred.append(1 if result.risk_score >= threshold else 0)
        y_scores.append(result.risk_score)
        times.append(result.inference_time_ms)

        # Save score
        existing = session.query(RiskScore).filter(RiskScore.transaction_id == txn.id).first()
        if not existing:
            session.add(RiskScore(
                transaction_id=txn.id,
                score=result.risk_score,
                risk_band=result.risk_band.value,
                reasoning="; ".join(result.top_reasons),
                recommended_action=result.recommended_action,
                model_version=result.model_used,
                inference_time_ms=result.inference_time_ms,
            ))

        if (i+1) % 10 == 0:
            print(f"  Scored {i+1}/{len(test_txns)}...")

    session.commit()
    session.close()

    # Compute metrics
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    from app.config import AVG_ORDER_VALUE, AVG_FRAUD_LOSS

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    try:
        auroc = roc_auc_score(y_true, [s/100.0 for s in y_scores])
    except Exception:
        auroc = None

    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    fp_cost      = round(fp * AVG_ORDER_VALUE, 2)
    tp_savings   = round(tp * AVG_FRAUD_LOSS, 2)
    fn_loss      = round(fn * AVG_FRAUD_LOSS, 2)
    net_impact   = round(tp_savings - fp_cost, 2)
    avg_time_ms  = round(sum(times)/len(times), 1)

    print()
    print("="*55)
    print("RISKCHECK EVALUATION RESULTS")
    print("="*55)
    print(f"Samples:       {len(y_true)} (fraud={sum(y_true)}, legit={len(y_true)-sum(y_true)})")
    print(f"Threshold:     {threshold}")
    print()
    print("CLASSIFICATION METRICS:")
    print(f"  Precision:   {prec:.4f}  (target >= 0.80)")
    print(f"  Recall:      {rec:.4f}  (target >= 0.75)")
    print(f"  F1 Score:    {f1:.4f}  (target >= 0.77)")
    print(f"  AUROC:       {auroc:.4f}  (target >= 0.85)" if auroc else "  AUROC:       N/A")
    print(f"  FP Rate:     {fpr:.4f}  (target <= 0.12)")
    print()
    print("CONFUSION MATRIX:")
    print(f"  True Positives:  {tp}")
    print(f"  False Positives: {fp}")
    print(f"  True Negatives:  {tn}")
    print(f"  False Negatives: {fn}")
    print()
    print("FINANCIAL IMPACT (Rs.):")
    print(f"  FP cost  (lost sales):  Rs.{fp_cost:>10,.2f}")
    print(f"  TP savings (caught):    Rs.{tp_savings:>10,.2f}")
    print(f"  FN loss (missed):       Rs.{fn_loss:>10,.2f}")
    print(f"  NET IMPACT:             Rs.{net_impact:>10,.2f}")
    print()
    print(f"  Avg inference time:  {avg_time_ms} ms")
    print("="*55)

    # KPI check
    print()
    print("KPI TARGET CHECK:")
    print(f"  Precision >= 0.80: {'PASS' if prec >= 0.80 else 'FAIL'} ({prec:.3f})")
    print(f"  Recall    >= 0.75: {'PASS' if rec  >= 0.75 else 'FAIL'} ({rec:.3f})")
    print(f"  F1        >= 0.77: {'PASS' if f1   >= 0.77 else 'FAIL'} ({f1:.3f})")
    if auroc:
        print(f"  AUROC     >= 0.85: {'PASS' if auroc >= 0.85 else 'FAIL'} ({auroc:.3f})")
    print(f"  FP Rate   <= 0.12: {'PASS' if fpr  <= 0.12 else 'FAIL'} ({fpr:.3f})")
    print(f"  Net Impact  > 0  : {'PASS' if net_impact > 0 else 'FAIL'} (Rs.{net_impact:,.0f})")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    t = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    asyncio.run(run_sample_eval(n, t))
