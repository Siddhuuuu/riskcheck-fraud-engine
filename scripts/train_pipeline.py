"""
RiskCheck — End-to-End GPU ML Training & Benchmark Runner
Trains and benchmarks strictly leak-free chronological OOT pipelines across:
  1. IEEE-CIS E-Commerce Transactions (590,540 real txns; third-party leaky cols stripped)
  2. ULB European Credit Card Fraud (284,807 real txns; 0.173% extreme imbalance)
  3. Semantic Checkout Return & Ring Fraud Dataset (25,000 chronological txns) -> exports live model bundle

Outputs:
  - artifacts/checkout_risk_bundle.joblib   (production model loaded by FastAPI RiskScorer)
  - artifacts/benchmark_summary.json        (verified ablation tables for /api/benchmarks & README)
  - data/ieee_cis_benchmark.png
  - data/creditcard_benchmark.png
  - data/checkout_benchmark.png
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Force UTF-8 output on Windows consoles
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import ARTIFACTS_DIR, DATA_DIR
from app.data.generator import generate_customers, generate_transactions
from app.ml.datasets import load_creditcard, load_ieee_cis, split_chronological_4way
from app.ml.features import (
    build_checkout_feature_matrix,
    build_creditcard_feature_matrix,
    build_ieee_feature_matrix,
)
from app.ml.trainer import run_ablation_training


def _ieee_heuristic_probs(df_feats: pd.DataFrame) -> np.ndarray:
    score = np.full(len(df_feats), 0.05, dtype=np.float64)
    amt = df_feats["transaction_amt"].fillna(0.0).to_numpy()
    score += np.where((amt > 250) | (amt < 12), 0.18, 0.0)
    score += np.where(df_feats["is_night"].to_numpy() == 1, 0.12, 0.0)
    score += np.where(df_feats["card_tx_count_1h"].to_numpy() >= 2, 0.22, 0.0)
    score += np.where(df_feats["card_amt_ratio_to_avg"].to_numpy() >= 3.0, 0.15, 0.0)
    score += np.where(df_feats["device_distinct_cards"].to_numpy() >= 3, 0.22, 0.0)
    return np.clip(score, 0.0, 0.99)


def _creditcard_heuristic_probs(df_feats: pd.DataFrame) -> np.ndarray:
    score = np.full(len(df_feats), 0.01, dtype=np.float64)
    amt = df_feats["transaction_amt"].fillna(0.0).to_numpy()
    vnorm = df_feats["v_l2_norm"].fillna(0.0).to_numpy()
    vel = df_feats["global_tx_last_60s"].fillna(0.0).to_numpy()
    score += np.where(vnorm > 9.0, 0.45, np.where(vnorm > 6.5, 0.15, 0.0))
    score += np.where((amt < 2.0) | (amt > 300.0), 0.15, 0.0)
    score += np.where(vel > 4.0, 0.10, 0.0)
    return np.clip(score, 0.0, 0.99)


def _checkout_heuristic_probs(df_feats: pd.DataFrame) -> np.ndarray:
    score = np.full(len(df_feats), 0.05, dtype=np.float64)
    score += np.where(df_feats["customer_return_rate"].to_numpy() > 0.35, 0.25, 0.0)
    score += np.where(df_feats["cod_x_high_risk_cat"].to_numpy() > 0.5, 0.20, 0.0)
    score += np.where(df_feats["customer_dispute_count"].to_numpy() >= 3, 0.20, 0.0)
    score += np.where(df_feats["tx_count_1h"].to_numpy() >= 1, 0.18, 0.0)
    score += np.where(df_feats["device_distinct_users_all"].to_numpy() >= 2, 0.22, 0.0)
    return np.clip(score, 0.0, 0.99)


def _print_table(title: str, meta: dict) -> None:
    print("\n" + "=" * 92)
    print(f"BENCHMARK: {title} | Device={meta['device_used'].upper()} | Splits={meta['split_sizes']}")
    print("=" * 92)
    print(f"{'Model Tier':<22} | {'AUROC':>7} | {'PR-AUC':>7} | {'Brier':>7} | {'R@1%FPR':>8} | {'Prec':>6} | {'Rec':>6} | {'Net EV':>12}")
    print("-" * 92)
    for r in meta["ablation"]:
        cur = "₹" if r["currency"] == "INR" else "$"
        print(
            f"{r['model_name']:<22} | {r['auroc']:>7.4f} | {r['pr_auc']:>7.4f} | {r['brier_score']:>7.4f} | "
            f"{r['recall_at_1pct_fpr']:>8.4f} | {r['precision']:>6.3f} | {r['recall']:>6.3f} | "
            f"{cur}{r['net_impact']:>10,.0f}"
        )
    if "policy_tiers" in meta:
        print("-" * 92)
        print("Operating Tiers (Calibrated Ensemble):")
        for k, tier in meta["policy_tiers"].items():
            cur = "₹" if tier["currency"] == "INR" else "$"
            print(
                f"  • {k:<22} t={tier['threshold_pct']:>2d}% | FPR={tier['false_positive_rate']:.4f} | "
                f"Prec={tier['precision']:.3f} | Rec={tier['recall']:.3f} | Net EV={cur}{tier['net_impact']:>10,.0f}"
            )
    print("=" * 92)


def main() -> None:
    t_start = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    summary = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "benchmarks": {}}

    # ─── 1. IEEE-CIS 590,540 Real Transactions ───────────────────────────────
    print("\n[1/3] Loading & sanitizing IEEE-CIS (590,540 real transactions)...")
    ieee_df = load_ieee_cis(drop_leaky=True)
    n_ieee = len(ieee_df)
    i1 = int(n_ieee * 0.65)
    i2 = int(n_ieee * 0.75)
    i3 = int(n_ieee * 0.85)

    print("  Building strictly causal point-in-time IEEE-CIS features (no future leakage)...")
    X_ieee, _ = build_ieee_feature_matrix(ieee_df, fit_encoder_slice=i1)
    y_ieee = ieee_df["is_fraud"].to_numpy(dtype=int)
    amt_ieee = ieee_df["transaction_amt"].to_numpy(dtype=float)

    _, _, ieee_meta = run_ablation_training(
        dataset_name="IEEE-CIS E-Commerce (590,540 Real Txns)",
        X_train=X_ieee.iloc[:i1], y_train=y_ieee[:i1],
        X_val_early=X_ieee.iloc[i1:i2], y_val_early=y_ieee[i1:i2],
        X_val_calib=X_ieee.iloc[i2:i3], y_val_calib=y_ieee[i2:i3],
        X_test=X_ieee.iloc[i3:], y_test=y_ieee[i3:],
        heuristic_calib_probs=_ieee_heuristic_probs(X_ieee.iloc[i2:i3]),
        heuristic_test_probs=_ieee_heuristic_probs(X_ieee.iloc[i3:]),
        amounts_calib=amt_ieee[i2:i3],
        amounts_test=amt_ieee[i3:],
        fp_rate_cap=0.05,
        currency="USD",
        plot_path=DATA_DIR / "ieee_cis_benchmark.png",
        model_version="ieee-cascade-v1",
    )
    _print_table("IEEE-CIS (590,540 Real E-Commerce Txns, OOT 15% Test)", ieee_meta)
    summary["benchmarks"]["ieee_cis_590k"] = ieee_meta

    # ─── 2. CreditCard 284,807 Real Transactions ─────────────────────────────
    print("\n[2/3] Loading ULB CreditCard Fraud (284,807 real transactions, 0.173% fraud)...")
    cc_df = load_creditcard()
    n_cc = len(cc_df)
    c1, c2, c3 = int(n_cc * 0.65), int(n_cc * 0.75), int(n_cc * 0.85)
    X_cc = build_creditcard_feature_matrix(cc_df)
    y_cc = cc_df["is_fraud"].to_numpy(dtype=int)
    amt_cc = cc_df["transaction_amt"].to_numpy(dtype=float)

    _, _, cc_meta = run_ablation_training(
        dataset_name="ULB CreditCard Fraud (284,807 Real Txns)",
        X_train=X_cc.iloc[:c1], y_train=y_cc[:c1],
        X_val_early=X_cc.iloc[c1:c2], y_val_early=y_cc[c1:c2],
        X_val_calib=X_cc.iloc[c2:c3], y_val_calib=y_cc[c2:c3],
        X_test=X_cc.iloc[c3:], y_test=y_cc[c3:],
        heuristic_calib_probs=_creditcard_heuristic_probs(X_cc.iloc[c2:c3]),
        heuristic_test_probs=_creditcard_heuristic_probs(X_cc.iloc[c3:]),
        amounts_calib=amt_cc[c2:c3],
        amounts_test=amt_cc[c3:],
        fp_rate_cap=0.01,
        currency="EUR",
        plot_path=DATA_DIR / "creditcard_benchmark.png",
        model_version="creditcard-cascade-v1",
    )
    _print_table("ULB CreditCard (284,807 Real Card Txns, OOT 15% Test)", cc_meta)
    summary["benchmarks"]["creditcard_284k"] = cc_meta

    # ─── 3. Production Checkout Return & Ring Fraud Model ────────────────────
    print("\n[3/3] Generating & training Production Checkout Model (25,000 chronological txns)...")
    cust_df = generate_customers(num_customers=5000)
    chk_df = generate_transactions(cust_df, num_transactions=25000)
    n_chk = len(chk_df)
    k1, k2, k3 = int(n_chk * 0.65), int(n_chk * 0.75), int(n_chk * 0.85)

    X_chk = build_checkout_feature_matrix(chk_df, online_parity_mode=False)
    y_chk = chk_df["is_fraud"].astype(int).to_numpy()
    amt_chk = chk_df["order_amount"].to_numpy(dtype=float)

    bundle_path = ARTIFACTS_DIR / "checkout_risk_bundle.joblib"
    _, _, chk_meta = run_ablation_training(
        dataset_name="Semantic Checkout Return & Ring Fraud (25,000 Txns)",
        X_train=X_chk.iloc[:k1], y_train=y_chk[:k1],
        X_val_early=X_chk.iloc[k1:k2], y_val_early=y_chk[k1:k2],
        X_val_calib=X_chk.iloc[k2:k3], y_val_calib=y_chk[k2:k3],
        X_test=X_chk.iloc[k3:], y_test=y_chk[k3:],
        heuristic_calib_probs=_checkout_heuristic_probs(X_chk.iloc[k2:k3]),
        heuristic_test_probs=_checkout_heuristic_probs(X_chk.iloc[k3:]),
        amounts_calib=amt_chk[k2:k3],
        amounts_test=amt_chk[k3:],
        fp_rate_cap=0.06,
        currency="INR",
        plot_path=DATA_DIR / "checkout_benchmark.png",
        bundle_save_path=bundle_path,
        model_version="checkout-cascade-xgb-lgb-v1",
    )
    _print_table("Semantic Checkout Return & Ring Fraud (OOT 15% Test)", chk_meta)
    summary["benchmarks"]["checkout_25k"] = chk_meta

    summary_path = ARTIFACTS_DIR / "benchmark_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = round(time.perf_counter() - t_start, 2)
    print(f"\nComplete ML pipeline finished in {elapsed}s.")
    print(f"   Saved production bundle: {bundle_path}")
    print(f"   Saved benchmark report:  {summary_path}")


if __name__ == "__main__":
    main()
