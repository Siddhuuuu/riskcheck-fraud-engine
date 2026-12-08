"""
Calibration & Cost-Sensitive Evaluation Metric Tests.
"""
import numpy as np

from app.ml.evaluator import evaluate_predictions, find_cost_optimal_threshold, recall_at_fpr_target
from app.ml.trainer import PlattCalibrator


def test_recall_at_fpr_target_monotonic():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.2, 0.6, 0.3, 0.7, 0.85, 0.95])
    r_at_0 = recall_at_fpr_target(y_true, y_prob, 0.0)
    r_at_25 = recall_at_fpr_target(y_true, y_prob, 0.25)
    assert r_at_0 == 0.75
    assert r_at_25 == 1.0


def test_platt_calibrator_preserves_monotonic_ranking_and_improves_brier():
    y = np.array([0] * 100 + [1] * 20)
    # Poorly calibrated raw probabilities compressed around [0.45, 0.65]
    raw = np.concatenate([np.linspace(0.45, 0.55, 100), np.linspace(0.56, 0.65, 20)])
    cal = PlattCalibrator().fit(raw, y)
    calibrated = cal.predict(raw)

    assert np.all(np.diff(calibrated) >= -1e-9)
    res_raw = evaluate_predictions("raw", y, raw, threshold_pct=55)
    res_cal = evaluate_predictions("cal", y, calibrated, threshold_pct=50)
    assert res_cal.brier_score < res_raw.brier_score


def test_cost_optimal_threshold_respects_fpr_cap():
    y_true = np.array([0] * 100 + [1] * 10)
    y_prob = np.concatenate([np.linspace(0.01, 0.40, 100), np.linspace(0.45, 0.95, 10)])
    t_opt, _ = find_cost_optimal_threshold(y_true, y_prob, fp_rate_cap=0.05)
    res = evaluate_predictions("test", y_true, y_prob, threshold_pct=t_opt)
    assert res.false_positive_rate <= 0.05
    assert res.recall >= 0.9
