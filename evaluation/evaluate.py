"""
RiskCheck — Standalone Causal Test-Set Evaluation Script
Usage: python -m evaluation.evaluate [threshold]
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve

from app.api.routes import _load_eval_rows, _persist_eval_scores
from app.config import DATA_DIR
from app.core.feature_store import CausalFeatureStore
from app.core.risk_scorer import RiskScorer
from app.models.database import RiskScore, init_db
from app.models.schemas import RiskScoreRequest
from evaluation.metrics import compute_risk_metrics


async def run_evaluation(threshold: int = 50):
    """Score chronological test-set transactions through isolated CausalFeatureStore + ML."""
    init_db()
    try:
        train_rows, test_rows, cust_map = _load_eval_rows()
    except Exception:
        print("[ERROR] No test-set transactions found. Run `POST /api/generate-data` first.")
        return None

    print("\nRiskCheck Chronological Evaluation")
    print("=" * 64)
    print(f"Train Warmup: {len(train_rows):,} | OOT Test: {len(test_rows):,} | Threshold: {threshold}")
    print("=" * 64)

    store = CausalFeatureStore()
    store.warmup([
        {
            "customer_id": r["customer_id"],
            "amount": r["order_amount"],
            "timestamp_sec": r["timestamp_sec"],
            "device_fingerprint": r["device_fingerprint"],
            "ip_address": r["customer_ip"],
        }
        for r in train_rows
    ])
    scorer = RiskScorer(feature_store=store)

    y_true, y_pred, y_probs, inference_times, db_scores = [], [], [], [], []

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
        res = await scorer.score_transaction(req)
        y_true.append(1 if row["is_fraud"] else 0)
        y_pred.append(1 if res.risk_score >= threshold else 0)
        y_probs.append(res.calibrated_probability)
        inference_times.append(res.inference_time_ms)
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

    _persist_eval_scores(db_scores)
    metrics = compute_risk_metrics(y_true, y_pred, y_probs, threshold, inference_times)

    print(
        f"\nAUROC={metrics.auroc} | PR-AUC={metrics.pr_auc} | Brier={metrics.brier_score} | "
        f"Prec={metrics.precision:.3f} | Rec={metrics.recall:.3f} | FPR={metrics.false_positive_rate:.3f}"
    )
    print(f"Latency (ms): Avg={metrics.avg_inference_time_ms} | P50={metrics.p50_inference_time_ms} | P99={metrics.p99_inference_time_ms}")
    print(f"Net Financial Impact: ₹{metrics.net_impact_inr:,.2f}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    axes[0].set_title("Confusion Matrix (OOT Test)")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Legit", "Fraud"])
    axes[0].set_yticklabels(["Legit", "Fraud"])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i][j]), ha="center", va="center", color="white" if cm[i][j] > cm.max() / 2 else "black")

    if metrics.auroc is not None:
        fpr_c, tpr_c, _ = roc_curve(y_true, y_probs)
        axes[1].plot(fpr_c, tpr_c, "b-", lw=2, label=f"AUROC = {metrics.auroc:.4f} | PR-AUC = {metrics.pr_auc:.4f}")
        axes[1].plot([0, 1], [0, 1], "r--", alpha=0.5)
        axes[1].set_title("ROC Curve")
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(DATA_DIR / "evaluation_results.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open(DATA_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics.model_dump(), f, indent=2)

    return metrics


if __name__ == "__main__":
    thresh = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    asyncio.run(run_evaluation(thresh))
