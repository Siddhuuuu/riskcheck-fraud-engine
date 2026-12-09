"""
RiskCheck — Comprehensive ML & Cost-Sensitive Risk Evaluation Suite
Computes AUROC, PR-AUC (Average Precision), Brier calibration loss,
Recall@Fixed-FPR, and Net Expected Monetary Value across thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ModelEvalResult:
    model_name: str
    samples: int
    fraud_count: int
    fraud_rate: float
    auroc: float
    pr_auc: float
    brier_score: float
    recall_at_1pct_fpr: float
    recall_at_5pct_fpr: float
    threshold_pct: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    fp_cost: float
    tp_savings: float
    fn_loss: float
    net_impact: float
    currency: str = "USD"
    inference_ms_total: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def recall_at_fpr_target(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    """Compute exact TPR achievable at or below `max_fpr` on the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: Optional[np.ndarray] = None,
    avg_fp_cost: float = 50.0,
    avg_fraud_recovery: float = 120.0,
    fp_rate_cap: float = 0.10,
) -> Tuple[int, float]:
    """
    Grid-search threshold on validation/calibration split to maximize
    Net Expected Value subject to False Positive Rate <= fp_rate_cap.
    When per-row `amounts` are provided, uses transaction-exact dollar/rupee EV:
      - Fraud caught (TP): saves `amount`
      - Legitimate blocked/frictioned (FP): loses `0.08 * amount` margin + review friction (or `avg_fp_cost`)
    """
    best_thresh = 50
    best_ev = -float("inf")

    for t in range(10, 96, 1):
        prob_cut = t / 100.0
        preds = (y_prob >= prob_cut).astype(int)
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        if fpr > fp_rate_cap:
            continue

        if amounts is not None:
            tp_save = float(amounts[(y_true == 1) & (preds == 1)].sum())
            # False positive business cost: 5% conversion abandonment friction + $1.50 ops/3DS check
            fp_cost = float((amounts[(y_true == 0) & (preds == 1)] * 0.05 + 1.5).sum())
            ev = tp_save - fp_cost
        else:
            ev = float(tp * avg_fraud_recovery - fp * avg_fp_cost)

        if ev > best_ev:
            best_ev = ev
            best_thresh = t

    return best_thresh, round(best_ev, 2)


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold_pct: int,
    amounts: Optional[np.ndarray] = None,
    avg_fp_cost: float = 50.0,
    avg_fraud_recovery: float = 120.0,
    currency: str = "USD",
    inference_ms_total: float = 0.0,
) -> ModelEvalResult:
    """Compute all discrimination, calibration, and business-cost metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    preds = (y_prob >= (threshold_pct / 100.0)).astype(int)

    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
    brier = brier_score_loss(y_true, y_prob)

    r_1pct = recall_at_fpr_target(y_true, y_prob, 0.01)
    r_5pct = recall_at_fpr_target(y_true, y_prob, 0.05)

    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    if amounts is not None:
        amounts_arr = np.asarray(amounts, dtype=float)
        tp_savings = float(amounts_arr[(y_true == 1) & (preds == 1)].sum())
        fn_loss = float(amounts_arr[(y_true == 1) & (preds == 0)].sum())
        fp_cost = float((amounts_arr[(y_true == 0) & (preds == 1)] * 0.05 + 1.5).sum())
    else:
        tp_savings = float(tp * avg_fraud_recovery)
        fn_loss = float(fn * avg_fraud_recovery)
        fp_cost = float(fp * avg_fp_cost)

    net_impact = tp_savings - fp_cost

    return ModelEvalResult(
        model_name=model_name,
        samples=int(len(y_true)),
        fraud_count=int(y_true.sum()),
        fraud_rate=round(float(y_true.mean()), 5),
        auroc=round(float(auroc), 4),
        pr_auc=round(float(pr_auc), 4),
        brier_score=round(float(brier), 5),
        recall_at_1pct_fpr=round(float(r_1pct), 4),
        recall_at_5pct_fpr=round(float(r_5pct), 4),
        threshold_pct=int(threshold_pct),
        precision=round(float(prec), 4),
        recall=round(float(rec), 4),
        f1_score=round(float(f1), 4),
        false_positive_rate=round(float(fpr), 4),
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
        fp_cost=round(fp_cost, 2),
        tp_savings=round(tp_savings, 2),
        fn_loss=round(fn_loss, 2),
        net_impact=round(net_impact, 2),
        currency=currency,
        inference_ms_total=round(inference_ms_total, 2),
    )


def save_ablation_plots(
    dataset_label: str,
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    ablation_results: List[ModelEvalResult],
    out_path: Path,
) -> None:
    """Save 2x2 diagnostic plot: ROC Curve, PR Curve, Calibration Curve, and Model Ablation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"RiskCheck Out-Of-Time Evaluation — {dataset_label}", fontsize=14, fontweight="bold")

    # 1. ROC Curves
    ax = axes[0, 0]
    for name, prob in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc_v = roc_auc_score(y_true, prob)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_v:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC Curve (Log Zoom Focus <20% FPR)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.25)

    # 2. Precision-Recall Curves
    ax = axes[0, 1]
    baseline_pr = float(np.mean(y_true))
    for name, prob in model_probs.items():
        prec_c, rec_c, _ = precision_recall_curve(y_true, prob)
        ap = average_precision_score(y_true, prob)
        ax.plot(rec_c, prec_c, lw=2, label=f"{name} (PR-AUC={ap:.4f})")
    ax.axhline(baseline_pr, color="k", linestyle="--", alpha=0.4, label=f"Baseline ({baseline_pr:.3f})")
    ax.set_title("Precision-Recall Curve (Imbalance Standard)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.25)

    # 3. Calibration Reliability Diagram
    ax = axes[1, 0]
    for name, prob in model_probs.items():
        try:
            prob_true, prob_pred = calibration_curve(y_true, np.clip(prob, 0.0, 1.0), n_bins=10, strategy="quantile")
        except Exception:
            prob_true, prob_pred = calibration_curve(y_true, np.clip(prob, 0.0, 1.0), n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_true, np.clip(prob, 0.0, 1.0))
        ax.plot(prob_pred, prob_true, "o-", lw=1.8, label=f"{name} (Brier={brier:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly Calibrated")
    ax.set_title("Probability Calibration Curve")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraud Fraction")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)

    # 4. Ablation Comparison Bar Chart (AUROC & PR-AUC & R@1%FPR)
    ax = axes[1, 1]
    names = [r.model_name for r in ablation_results]
    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, [r.auroc for r in ablation_results], w, label="AUROC")
    ax.bar(x, [r.pr_auc for r in ablation_results], w, label="PR-AUC")
    ax.bar(x + w, [r.recall_at_1pct_fpr for r in ablation_results], w, label="Recall@1%FPR")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Ablation Comparison (OOT Test)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
