"""
RiskCheck — Standalone Evaluation Script
Scores the test set and prints a detailed evaluation report.
Usage: python -m evaluation.evaluate
"""
import asyncio
import sys
import os
import json
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from app.models.database import get_session, Transaction, Customer, RiskScore, init_db
from app.models.schemas import RiskScoreRequest
from app.core.risk_scorer import RiskScorer
from app.config import AVG_ORDER_VALUE, AVG_FRAUD_LOSS, DATA_DIR
from evaluation.metrics import compute_risk_metrics, compute_financial_impact


async def run_evaluation(threshold: int = 50):
    """Score all test-set transactions and compute evaluation metrics."""
    init_db()
    session = get_session()

    # Get test set
    test_txns = session.query(Transaction).filter(
        Transaction.dataset_split == "test"
    ).all()

    if not test_txns:
        print("❌ No test-set transactions found. Run data generation first:")
        print("   POST http://localhost:8000/api/generate-data")
        session.close()
        return

    print(f"\n🛡️  RiskCheck Evaluation")
    print(f"{'='*60}")
    print(f"Test set size: {len(test_txns)} transactions")
    print(f"Threshold: {threshold}")
    print(f"{'='*60}\n")

    scorer = RiskScorer()

    y_true = []
    y_pred = []
    y_scores = []
    inference_times = []

    total = len(test_txns)
    for i, txn in enumerate(test_txns):
        # Get customer info
        customer = session.query(Customer).filter(
            Customer.id == txn.customer_id
        ).first()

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
            time_of_day="afternoon",
            basket_has_multiple_high_value=txn.basket_has_multiple_high_value or False,
            discount_percentage=txn.discount_percentage or 0.0,
        )

        result = await scorer.score_transaction(req)

        y_true.append(1 if txn.is_fraud else 0)
        y_pred.append(1 if result.risk_score >= threshold else 0)
        y_scores.append(result.risk_score)
        inference_times.append(result.inference_time_ms)

        # Save score
        try:
            db_score = RiskScore(
                transaction_id=txn.id,
                score=result.risk_score,
                risk_band=result.risk_band.value,
                reasoning="; ".join(result.top_reasons),
                recommended_action=result.recommended_action,
                model_version=result.model_used,
                inference_time_ms=result.inference_time_ms,
            )
            session.add(db_score)
            if (i + 1) % 100 == 0:
                session.commit()
        except Exception:
            pass

        # Progress
        if (i + 1) % 50 == 0 or (i + 1) == total:
            pct = (i + 1) / total * 100
            print(f"  Scored {i+1}/{total} ({pct:.0f}%)")

    session.commit()
    session.close()

    # Compute metrics
    metrics = compute_risk_metrics(
        y_true, y_pred, y_scores, threshold, inference_times
    )

    # Print report
    print(f"\n{'='*60}")
    print(f"📊 EVALUATION RESULTS")
    print(f"{'='*60}\n")

    print(f"Classification Metrics (threshold={threshold}):")
    print(f"  Precision:       {metrics.precision:.4f}")
    print(f"  Recall:          {metrics.recall:.4f}")
    print(f"  F1 Score:        {metrics.f1_score:.4f}")
    print(f"  AUROC:           {metrics.auroc:.4f}" if metrics.auroc else "  AUROC:           N/A")
    print(f"  FP Rate:         {metrics.false_positive_rate:.4f}")
    print()

    print(f"Confusion Matrix:")
    print(f"  True Positives:  {metrics.true_positives}")
    print(f"  False Positives: {metrics.false_positives}")
    print(f"  True Negatives:  {metrics.true_negatives}")
    print(f"  False Negatives: {metrics.false_negatives}")
    print()

    print(f"💰 Financial Impact:")
    print(f"  ₹ FP Cost (lost sales):  ₹{metrics.fp_cost_inr:,.2f}")
    print(f"  ₹ TP Savings (caught):   ₹{metrics.tp_savings_inr:,.2f}")
    print(f"  ₹ FN Loss (missed):      ₹{metrics.fn_loss_inr:,.2f}")
    print(f"  ₹ Net Impact:            ₹{metrics.net_impact_inr:,.2f}")
    print()

    print(f"⏱️  Avg Inference Time:     {metrics.avg_inference_time_ms:.1f} ms")
    print(f"{'='*60}\n")

    # Save confusion matrix plot
    try:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Confusion Matrix
        ax = axes[0]
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Legit', 'Fraud'])
        ax.set_yticklabels(['Legit', 'Fraud'])

        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i][j]),
                        ha="center", va="center", fontsize=16,
                        color="white" if cm[i][j] > cm.max()/2 else "black")

        # ROC Curve
        ax2 = axes[1]
        if metrics.auroc is not None:
            fpr_curve, tpr_curve, _ = roc_curve(
                y_true, [s / 100.0 for s in y_scores]
            )
            ax2.plot(fpr_curve, tpr_curve, 'b-', linewidth=2,
                     label=f'AUROC = {metrics.auroc:.4f}')
            ax2.plot([0, 1], [0, 1], 'r--', alpha=0.5, label='Random')
            ax2.set_xlabel('False Positive Rate', fontsize=12)
            ax2.set_ylabel('True Positive Rate', fontsize=12)
            ax2.set_title('ROC Curve', fontsize=14, fontweight='bold')
            ax2.legend(fontsize=11)
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = str(DATA_DIR / "evaluation_results.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"📈 Plots saved to: {plot_path}")
    except Exception as e:
        print(f"⚠️  Failed to save plots: {e}")

    # Save metrics to JSON
    try:
        metrics_path = str(DATA_DIR / "evaluation_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics.model_dump(), f, indent=2)
        print(f"📋 Metrics saved to: {metrics_path}")
    except Exception as e:
        print(f"⚠️  Failed to save metrics: {e}")

    return metrics


if __name__ == "__main__":
    threshold = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    asyncio.run(run_evaluation(threshold))
