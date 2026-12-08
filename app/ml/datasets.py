"""
RiskCheck — Real Benchmark Dataset Loaders & Leakage Audit
Enforces strict chronological ordering and strips known third-party leaked columns.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from app.config import DATA_DIR

# Pre-computed columns in the third-party IEEE-CIS HuggingFace parquet that aggregate
# target (`is_fraud`) or counts across the entire 6-month timeline (target + future leakage).
LEAKY_IEEE_COLUMNS: frozenset[str] = frozenset({
    "card1_txn_count",
    "card1_avg_amt",
    "card1_historical_fraud_rate",
    "email_txn_count",
    "email_historical_fraud_rate",
    "is_high_risk_product",
    "amt_vs_card_avg_ratio",
})


@dataclass(frozen=True)
class ChronologicalSplits:
    """Four-way Out-Of-Time (OOT) chronological splits preventing leakage across stages."""

    train: pd.DataFrame        # Model weights + Bayesian priors
    val_early: pd.DataFrame    # GBDT early stopping only
    val_calib: pd.DataFrame    # Isotonic calibration + EV threshold selection
    test_oot: pd.DataFrame     # Strictly untouched future test set


def split_chronological_4way(
    df: pd.DataFrame,
    time_col: str,
    ratios: Tuple[float, float, float, float] = (0.65, 0.10, 0.10, 0.15),
) -> ChronologicalSplits:
    """Sort strictly ascending by timestamp and partition into non-overlapping future windows."""
    if not np.isclose(sum(ratios), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    i1 = round(n * ratios[0])
    i2 = round(n * (ratios[0] + ratios[1]))
    i3 = round(n * (ratios[0] + ratios[1] + ratios[2]))

    return ChronologicalSplits(
        train=ordered.iloc[:i1].reset_index(drop=True),
        val_early=ordered.iloc[i1:i2].reset_index(drop=True),
        val_calib=ordered.iloc[i2:i3].reset_index(drop=True),
        test_oot=ordered.iloc[i3:].reset_index(drop=True),
    )


def load_ieee_cis(path: Path | str | None = None, drop_leaky: bool = True) -> pd.DataFrame:
    """
    Load IEEE-CIS e-commerce transactions (590,540 rows).
    Drops pre-computed future-leaked columns by default and sorts chronologically.
    """
    parquet_path = Path(path) if path else (DATA_DIR / "ieee_cis.parquet")
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"IEEE-CIS dataset not found at {parquet_path}. "
            "Download from HuggingFace Kshitijbhatt1998/ieee-fraud-detection-pipeline-features."
        )

    df = pd.read_parquet(parquet_path)
    if drop_leaky:
        cols_present = [c for c in df.columns if c in LEAKY_IEEE_COLUMNS]
        if cols_present:
            df = df.drop(columns=cols_present)

    df = df.sort_values("transaction_dt", kind="mergesort").reset_index(drop=True)
    df["is_fraud"] = df["is_fraud"].astype(int)
    return df


def load_creditcard(path: Path | str | None = None) -> pd.DataFrame:
    """
    Load ULB European Credit Card Fraud dataset (284,807 real transactions).
    Sorted strictly ascending by Time.
    """
    csv_path = Path(path) if path else (DATA_DIR / "creditcard.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CreditCard dataset not found at {csv_path}. "
            "Download from HuggingFace David-Egea/Creditcard-fraud-detection."
        )

    df = pd.read_csv(csv_path)
    df = df.rename(columns={"Class": "is_fraud", "Time": "transaction_dt", "Amount": "transaction_amt"})
    df = df.sort_values("transaction_dt", kind="mergesort").reset_index(drop=True)
    df["is_fraud"] = df["is_fraud"].astype(int)
    return df
