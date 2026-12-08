"""
RiskCheck — GPU ML Training, Isotonic Calibration & Ablation Pipeline
Trains Heuristic vs. LogisticRegression vs. GPU XGBoost vs. LightGBM vs. Calibrated Ensemble
on strictly chronological 4-way Out-Of-Time splits (Train / Val-Early / Val-Calib / Test-OOT).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.evaluator import (
    ModelEvalResult,
    evaluate_predictions,
    find_cost_optimal_threshold,
    save_ablation_plots,
)


def detect_xgb_device() -> str:
    """Use CUDA RTX GPU when available for training, else fall back cleanly to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


HUMAN_FEATURE_LABELS: Dict[str, str] = {
    "order_amount": "Order amount",
    "log_order_amount": "Order value magnitude",
    "is_cod": "Cash-on-Delivery (COD) payment",
    "is_upi": "UPI payment channel",
    "is_card": "Card payment channel",
    "is_high_risk_category": "High-return-risk product category",
    "is_tier3": "Tier-3 delivery pincode",
    "is_tier2": "Tier-2 delivery pincode",
    "is_night_order": "Late-night checkout window",
    "customer_return_rate": "Historical customer return rate",
    "customer_dispute_count": "Prior customer chargebacks/disputes",
    "customer_account_age_days": "Customer account age",
    "discount_percentage": "Heavy promo/discount usage",
    "basket_has_multiple_high_value": "Multiple high-value items in basket",
    "tx_count_1h": "1-hour checkout velocity",
    "tx_count_24h": "24-hour checkout velocity",
    "amt_sum_24h": "24-hour cumulative spend",
    "amt_ratio_to_user_avg": "Spend spike vs customer baseline",
    "amt_zscore": "Spend statistical anomaly (z-score)",
    "time_since_last_tx_sec": "Seconds since prior transaction",
    "is_first_seen_customer": "First-seen customer entity",
    "prior_customer_tx_count": "Prior transaction history depth",
    "device_distinct_users_all": "Accounts sharing device (ring signal)",
    "ip_distinct_users_all": "Accounts sharing IP (ring signal)",
    "cod_x_high_risk_cat": "COD on high-risk electronics/fashion",
    "cod_x_log_amt": "High-value COD exposure",
    "new_acct_x_log_amt": "New account high-value order",
    "return_rate_x_disputes": "Return abuse + dispute interaction",
}


class PlattCalibrator:
    """Strictly monotonic probability calibrator (Platt scaling on clipped logit)."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, solver="lbfgs")

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self._lr.fit(self._to_logit(probs), np.asarray(y, dtype=int))
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(self._to_logit(probs))[:, 1]


@dataclass
class RiskModelBundle:
    """Serialized calibrated ensemble artifact with fast CPU online inference & TreeSHAP."""

    model_version: str
    feature_names: List[str]
    xgb_booster: xgb.Booster
    lgb_model: lgb.LGBMClassifier
    blend_weight_xgb: float
    calibrator: PlattCalibrator
    optimal_threshold: int
    feature_medians: Dict[str, float]
    trained_at: str
    metrics_summary: Dict[str, Any]

    def _ensure_cpu_inference_mode(self) -> None:
        if not getattr(self, "_cpu_ready", False):
            self.xgb_booster.set_param({"device": "cpu", "nthread": 1})
            self._cpu_ready = True

    def predict_with_explanations(self, feature_row: Dict[str, float]) -> Tuple[float, int, List[Tuple[str, float, float]]]:
        """
        Score a single aligned feature dictionary in ~1 ms on CPU without OpenMP contention.
        Returns: (calibrated_prob, score_0_100, top_3_contributions[(feat, shap_pts, val)])
        """
        self._ensure_cpu_inference_mode()
        vals = np.array(
            [float(feature_row.get(f, self.feature_medians.get(f, 0.0))) for f in self.feature_names],
            dtype=np.float32,
        ).reshape(1, -1)

        dmat = xgb.DMatrix(vals, feature_names=self.feature_names, nthread=1)
        xgb_prob = float(self.xgb_booster.predict(dmat)[0])
        lgb_prob = float(self.lgb_model.booster_.predict(vals, num_threads=1)[0])

        raw_blend = self.blend_weight_xgb * xgb_prob + (1.0 - self.blend_weight_xgb) * lgb_prob
        calib_prob = float(np.clip(self.calibrator.predict([raw_blend])[0], 0.0, 1.0))
        score_int = int(round(calib_prob * 100))

        # Exact TreeSHAP log-odds contributions from XGBoost (last column is bias)
        contribs = self.xgb_booster.predict(dmat, pred_contribs=True)[0][:-1]

        ranked = sorted(
            zip(self.feature_names, contribs, vals[0]),
            key=lambda x: x[1],
            reverse=True,
        )
        pos_factors = [(f, float(c), float(v)) for f, c, v in ranked if c > 0.02][:3]
        if not pos_factors:
            pos_factors = sorted(
                zip(self.feature_names, [float(c) for c in contribs], [float(v) for v in vals[0]]),
                key=lambda x: abs(x[1]),
                reverse=True,
            )[:3]

        return calib_prob, max(0, min(100, score_int)), pos_factors

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.xgb_booster.set_param({"device": "cpu", "nthread": 1})
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> "RiskModelBundle":
        bundle: RiskModelBundle = joblib.load(path)
        bundle._ensure_cpu_inference_mode()
        return bundle


def format_shap_reasons(factors: List[Tuple[str, float, float]]) -> List[str]:
    """Convert exact TreeSHAP log-odds contributions into clear merchant-facing explanations."""
    reasons = []
    for feat, contrib, val in factors:
        label = HUMAN_FEATURE_LABELS.get(feat, feat.replace("_", " ").title())
        direction = "+" if contrib >= 0 else ""
        impact = f"{direction}{contrib:.2f} log-odds"
        if feat in ("order_amount", "amt_sum_24h"):
            val_str = f"₹{val:,.0f}"
        elif feat == "customer_return_rate":
            val_str = f"{val:.1%}"
        elif feat == "discount_percentage":
            val_str = f"{val:.0f}%"
        elif feat.startswith("is_") or "_x_" in feat:
            if feat == "return_rate_x_disputes":
                val_str = f"{val:.2f} index"
            else:
                val_str = "Active" if val >= 0.5 else "Inactive"
        elif "ratio" in feat:
            val_str = f"{val:.2f}x avg"
        else:
            val_str = f"{val:g}"
        reasons.append(f"[{impact}] {label} ({val_str})")
    return reasons


def run_ablation_training(
    dataset_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val_early: pd.DataFrame,
    y_val_early: np.ndarray,
    X_val_calib: pd.DataFrame,
    y_val_calib: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    heuristic_test_probs: Optional[np.ndarray] = None,
    heuristic_calib_probs: Optional[np.ndarray] = None,
    amounts_calib: Optional[np.ndarray] = None,
    amounts_test: Optional[np.ndarray] = None,
    avg_fp_cost: float = 50.0,
    avg_fraud_recovery: float = 120.0,
    fp_rate_cap: float = 0.08,
    currency: str = "USD",
    plot_path: Optional[Path] = None,
    bundle_save_path: Optional[Path] = None,
    model_version: str = "cascade-v1",
) -> Tuple[List[ModelEvalResult], Optional[RiskModelBundle], Dict[str, Any]]:
    """
    Execute full 4-way chronological training + calibration + ablation evaluation.
    Returns (ablation_results, optional_saved_bundle, metadata_dict).
    """
    device = detect_xgb_device()
    feature_names = list(X_train.columns)
    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int(len(y_train) - pos_count))
    scale_pos = min(50.0, neg_count / pos_count)

    results: List[ModelEvalResult] = []
    test_probs_map: Dict[str, np.ndarray] = {}

    # ─── Tier 0: Rule-Based Heuristic Baseline ───────────────────────────────
    if heuristic_test_probs is not None:
        h_calib = heuristic_calib_probs if heuristic_calib_probs is not None else heuristic_test_probs
        h_thresh, _ = find_cost_optimal_threshold(
            y_val_calib if heuristic_calib_probs is not None else y_test,
            h_calib,
            amounts=amounts_calib if heuristic_calib_probs is not None else amounts_test,
            avg_fp_cost=avg_fp_cost,
            avg_fraud_recovery=avg_fraud_recovery,
            fp_rate_cap=fp_rate_cap,
        )
        res_h = evaluate_predictions(
            "Heuristic Rules",
            y_test,
            heuristic_test_probs,
            threshold_pct=h_thresh,
            amounts=amounts_test,
            avg_fp_cost=avg_fp_cost,
            avg_fraud_recovery=avg_fraud_recovery,
            currency=currency,
        )
        results.append(res_h)
        test_probs_map["Heuristic Rules"] = heuristic_test_probs

    # ─── Tier 1: Logistic Regression Baseline ────────────────────────────────
    t0 = time.perf_counter()
    lr_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=400, class_weight="balanced", C=0.5, random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_calib_prob = lr_pipe.predict_proba(X_val_calib)[:, 1]
    t_inf0 = time.perf_counter()
    lr_test_prob = lr_pipe.predict_proba(X_test)[:, 1]
    lr_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    lr_thresh, _ = find_cost_optimal_threshold(
        y_val_calib, lr_calib_prob, amounts=amounts_calib,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, fp_rate_cap=fp_rate_cap
    )
    results.append(evaluate_predictions(
        "Logistic Reg.", y_test, lr_test_prob, lr_thresh, amounts=amounts_test,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, currency=currency,
        inference_ms_total=lr_inf_ms
    ))
    test_probs_map["Logistic Reg."] = lr_test_prob

    # ─── Tier 2: GPU XGBoost (Hist + CUDA) ───────────────────────────────────
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    dval_early = xgb.DMatrix(X_val_early, label=y_val_early, feature_names=feature_names)
    dval_calib = xgb.DMatrix(X_val_calib, label=y_val_calib, feature_names=feature_names)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_names)

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": ["aucpr", "auc"],
        "tree_method": "hist",
        "device": device,
        "learning_rate": 0.04,
        "max_depth": 6,
        "min_child_weight": 5,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 2.0,
        "reg_alpha": 0.5,
        "scale_pos_weight": min(12.0, max(1.0, scale_pos * 0.5)),
        "seed": 42,
    }
    t_xgb = time.perf_counter()
    xgb_booster = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=900,
        evals=[(dtrain, "train"), (dval_early, "val_early")],
        early_stopping_rounds=50,
        verbose_eval=False,
    )
    xgb_train_sec = round(time.perf_counter() - t_xgb, 2)

    xgb_calib_prob = xgb_booster.predict(dval_calib)
    t_inf0 = time.perf_counter()
    xgb_test_prob = xgb_booster.predict(dtest)
    xgb_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    xgb_thresh, _ = find_cost_optimal_threshold(
        y_val_calib, xgb_calib_prob, amounts=amounts_calib,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, fp_rate_cap=fp_rate_cap
    )
    results.append(evaluate_predictions(
        f"XGBoost ({device.upper()})", y_test, xgb_test_prob, xgb_thresh, amounts=amounts_test,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, currency=currency,
        inference_ms_total=xgb_inf_ms
    ))
    test_probs_map[f"XGBoost ({device.upper()})"] = xgb_test_prob

    # ─── Tier 3: LightGBM ────────────────────────────────────────────────────
    t_lgb = time.perf_counter()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.04,
        num_leaves=63,
        subsample_for_bin=200000,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        min_child_samples=25,
        reg_lambda=2.0,
        scale_pos_weight=min(12.0, max(1.0, scale_pos * 0.5)),
        metric="average_precision",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    X_train_np = X_train.to_numpy(dtype=np.float32)
    X_val_np = X_val_early.to_numpy(dtype=np.float32)
    X_calib_np = X_val_calib.to_numpy(dtype=np.float32)
    X_test_np = X_test.to_numpy(dtype=np.float32)

    lgb_model.fit(
        X_train_np,
        y_train,
        eval_set=[(X_val_np, y_val_early)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    lgb_train_sec = round(time.perf_counter() - t_lgb, 2)

    lgb_calib_prob = lgb_model.predict_proba(X_calib_np)[:, 1]
    t_inf0 = time.perf_counter()
    lgb_test_prob = lgb_model.predict_proba(X_test_np)[:, 1]
    lgb_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    lgb_thresh, _ = find_cost_optimal_threshold(
        y_val_calib, lgb_calib_prob, amounts=amounts_calib,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, fp_rate_cap=fp_rate_cap
    )
    results.append(evaluate_predictions(
        "LightGBM", y_test, lgb_test_prob, lgb_thresh, amounts=amounts_test,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, currency=currency,
        inference_ms_total=lgb_inf_ms
    ))
    test_probs_map["LightGBM"] = lgb_test_prob

    # ─── Tier 4: Calibrated Ensemble (Blend + Platt Scaling + Cost Threshold) ─
    best_w, best_ap = 0.5, -1.0
    for w in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 0.85, 1.0):
        blend = w * xgb_calib_prob + (1.0 - w) * lgb_calib_prob
        ap = average_precision_score(y_val_calib, blend)
        if ap > best_ap:
            best_ap = ap
            best_w = w

    blend_calib = best_w * xgb_calib_prob + (1.0 - best_w) * lgb_calib_prob
    calibrator = PlattCalibrator().fit(blend_calib, y_val_calib)
    calib_val_probs = np.clip(calibrator.predict(blend_calib), 0.0, 1.0)

    opt_thresh, opt_val_ev = find_cost_optimal_threshold(
        y_val_calib, calib_val_probs, amounts=amounts_calib,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, fp_rate_cap=fp_rate_cap
    )

    t_inf0 = time.perf_counter()
    blend_test = best_w * xgb_test_prob + (1.0 - best_w) * lgb_test_prob
    calib_test_probs = np.clip(calibrator.predict(blend_test), 0.0, 1.0)
    ens_inf_ms = xgb_inf_ms + lgb_inf_ms + (time.perf_counter() - t_inf0) * 1000.0

    ens_res = evaluate_predictions(
        "Calibrated Ensemble", y_test, calib_test_probs, opt_thresh, amounts=amounts_test,
        avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, currency=currency,
        inference_ms_total=ens_inf_ms
    )
    results.append(ens_res)
    test_probs_map["Calibrated Ensemble"] = calib_test_probs

    # Multi-Tier Policy Breakdown calibrated on val_calib (Auto-Block <=0.5% FPR vs Step-Up <=2% FPR)
    policy_tiers = {}
    for tier_name, cap in [("auto_block_0.5pct_fpr", 0.005), ("step_up_1.5pct_fpr", 0.015), ("review_5pct_fpr", 0.05)]:
        t_cap, _ = find_cost_optimal_threshold(
            y_val_calib, calib_val_probs, amounts=amounts_calib,
            avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, fp_rate_cap=cap
        )
        policy_tiers[tier_name] = evaluate_predictions(
            tier_name, y_test, calib_test_probs, t_cap, amounts=amounts_test,
            avg_fp_cost=avg_fp_cost, avg_fraud_recovery=avg_fraud_recovery, currency=currency
        ).to_dict()

    if plot_path is not None:
        save_ablation_plots(dataset_name, y_test, test_probs_map, results, plot_path)

    # Top feature importances (XGBoost gain)
    gains = xgb_booster.get_score(importance_type="gain")
    top_features = sorted(gains.items(), key=lambda kv: kv[1], reverse=True)[:12]

    bundle: Optional[RiskModelBundle] = None
    if bundle_save_path is not None:
        medians = X_train.median(numeric_only=True).fillna(0.0).to_dict()
        bundle = RiskModelBundle(
            model_version=model_version,
            feature_names=feature_names,
            xgb_booster=xgb_booster,
            lgb_model=lgb_model,
            blend_weight_xgb=best_w,
            calibrator=calibrator,
            optimal_threshold=opt_thresh,
            feature_medians={str(k): float(v) for k, v in medians.items()},
            trained_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            metrics_summary=ens_res.to_dict(),
        )
        bundle.save(bundle_save_path)

    metadata = {
        "dataset": dataset_name,
        "device_used": device,
        "xgb_best_iteration": int(xgb_booster.best_iteration),
        "xgb_train_sec": xgb_train_sec,
        "lgb_train_sec": lgb_train_sec,
        "blend_weight_xgb": best_w,
        "cost_optimal_threshold": opt_thresh,
        "val_calib_expected_value": opt_val_ev,
        "split_sizes": {
            "train": int(len(X_train)),
            "val_early": int(len(X_val_early)),
            "val_calib": int(len(X_val_calib)),
            "test_oot": int(len(X_test)),
        },
        "top_features_by_gain": [{"feature": k, "gain": round(v, 2)} for k, v in top_features],
        "ablation": [r.to_dict() for r in results],
        "policy_tiers": policy_tiers,
    }

    return results, bundle, metadata
