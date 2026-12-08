"""
RiskCheck — Realistic Chronological E-Commerce Checkout Data Simulator
Generates strictly time-ordered Indian/global checkout transactions featuring:
- Persistent customer device/IP identities + realistic device changes
- Coordinated syndicate abuse rings sharing devices & IPs across accounts
- Continuous non-linear latent fraud risk log-odds (return abuse, velocity bursts,
  spend spikes, COD electronics risk, stealth noise) instead of trivial linear rules.
"""
from __future__ import annotations

import datetime
import math
import os
import random
import sys
import uuid
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from faker import Faker
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from app.config import (
    CITY_TIERS,
    DATA_DIR,
    HIGH_RISK_CATEGORIES,
    PAYMENT_METHODS,
    PRODUCT_CATEGORIES,
    RANDOM_SEED,
    REASON_CODES,
    TEST_SPLIT,
    TOTAL_TRANSACTIONS,
)
from app.data.seed_data import (
    CITIES,
    DELIVERY_PARTNERS,
    DEVICE_FINGERPRINT_PATTERNS,
    IP_ADDRESS_RANGES,
    MERCHANT_NAMES,
)

_PRICE_RANGES = {
    "electronics": (2000, 80000),
    "fashion_clothing": (300, 5000),
    "fashion_footwear": (500, 4000),
    "mobile_phones": (5000, 60000),
    "home_appliances": (1000, 30000),
    "beauty_personal_care": (200, 3000),
    "books": (150, 2000),
    "grocery_food": (100, 2000),
    "jewellery": (1000, 50000),
    "sports_fitness": (400, 10000),
    "toys_games": (300, 5000),
    "furniture": (2000, 50000),
    "kitchen": (300, 8000),
    "health_wellness": (200, 5000),
}


def _generate_unique_ip(rng: random.Random) -> str:
    template = rng.choice(IP_ADDRESS_RANGES)
    return template.format(rng.randint(1, 254), rng.randint(1, 254))


def _generate_unique_device(rng: random.Random) -> str:
    pattern = rng.choice(DEVICE_FINGERPRINT_PATTERNS)
    os_name = rng.choice(pattern["os"])
    browser = rng.choice(pattern["browser"])
    device_type = rng.choice(pattern["type"])
    hw_id = rng.randint(10000, 99999)
    return f"{os_name}-{browser}-{device_type}-{hw_id}"


def generate_customers(num_customers: int = 4000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate diverse customer profiles with realistic latent risk profiles."""
    np_rng = np.random.default_rng(seed)
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)

    # Create 15 syndicate ring pools of burner devices + IPs
    ring_devices = [f"Android-Chrome-Mobile-RING{idx:02d}" for idx in range(15)]
    ring_ips = [f"103.21.244.{10 + idx}" for idx in range(15)]

    customers = []
    for _ in range(num_customers):
        tier = np_rng.choice(list(CITY_TIERS.keys()), p=list(CITY_TIERS.values()))
        city = rng.choice(CITIES.get(tier, ["Unknown"]))

        u_type = rng.random()
        ring_id = -1
        if u_type < 0.08:
            # Ring / high-propensity account
            ring_id = rng.randrange(len(ring_devices))
            return_rate = round(float(np_rng.beta(4.0, 3.5)), 3)
            account_age_days = rng.randint(1, 35)
            dispute_count = rng.randint(1, 7)
            device_fp = ring_devices[ring_id]
            ip_addr = ring_ips[ring_id]
            base_spend = rng.uniform(3500, 18000)
        elif u_type < 0.22:
            # Moderate / opportunistic returner
            return_rate = round(float(np_rng.beta(2.5, 6.0)), 3)
            account_age_days = rng.randint(10, 180)
            dispute_count = int(np_rng.poisson(0.7))
            device_fp = _generate_unique_device(rng)
            ip_addr = _generate_unique_ip(rng)
            base_spend = rng.uniform(1200, 8000)
        else:
            # Legitimate steady shopper
            return_rate = round(float(np_rng.beta(1.2, 12.0)), 3)
            account_age_days = rng.randint(30, 1200)
            dispute_count = 0 if rng.random() < 0.94 else 1
            device_fp = _generate_unique_device(rng)
            ip_addr = _generate_unique_ip(rng)
            base_spend = rng.uniform(600, 6000)

        customers.append({
            "customer_id": str(uuid.UUID(int=rng.getrandbits(128))),
            "email_hash": fake.sha256()[:16],
            "return_rate": return_rate,
            "dispute_count": dispute_count,
            "account_age_days": account_age_days,
            "city": city,
            "tier": str(tier),
            "ip_address": ip_addr,
            "device_fingerprint": device_fp,
            "base_spend": round(base_spend, 2),
            "ring_id": ring_id,
        })

    return pd.DataFrame(customers)


def generate_transactions(
    customers_df: pd.DataFrame,
    num_transactions: int = TOTAL_TRANSACTIONS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate strictly chronologically sorted transactions across a 90-day window.
    Labels use continuous latent risk log-odds combining non-linear interactions,
    causal velocity bursts, spend anomalies, and syndicate device-ring fanout.
    """
    np_rng = np.random.default_rng(seed)
    rng = random.Random(seed)

    pm_keys = list(PAYMENT_METHODS.keys())
    pm_probs = np.array(list(PAYMENT_METHODS.values()), dtype=float)
    pm_probs /= pm_probs.sum()

    base_start = datetime.datetime(2026, 1, 1, 0, 0, 0)
    horizon_sec = 90 * 86400

    # Generate strictly sorted timestamps including occasional burst sessions
    timestamps_sec = np_rng.uniform(0, horizon_sec, size=num_transactions)
    timestamps_sec.sort()

    # Pre-index customers for O(1) lookup + track causal state during simulation
    cust_records = customers_df.to_dict("records")
    n_cust = len(cust_records)

    cust_tx_times: Dict[str, List[float]] = {}
    cust_amt_sum: Dict[str, float] = {}
    cust_amt_cnt: Dict[str, int] = {}
    device_seen_users: Dict[str, set] = {}
    ip_seen_users: Dict[str, set] = {}

    rows = []
    # Inject bursts by occasionally re-sampling a recent high-risk/ring customer
    last_burst_cust = None

    for i in range(num_transactions):
        t_sec = float(timestamps_sec[i])
        if last_burst_cust is not None and rng.random() < 0.06:
            cust = last_burst_cust
            # Tighten timestamp delta to simulate rapid 1h burst
            t_sec = max(t_sec, rows[-1]["timestamp_sec"] + rng.uniform(10.0, 300.0)) if rows else t_sec
        else:
            cust = cust_records[rng.randrange(n_cust)]
            if cust["ring_id"] >= 0 or cust["return_rate"] > 0.30:
                last_burst_cust = cust
            else:
                last_burst_cust = None

        cid = cust["customer_id"]
        category = rng.choice(PRODUCT_CATEGORIES)
        p_min, p_max = _PRICE_RANGES.get(category, (500, 5000))

        # Order amount tied partially to customer baseline + long-tail anomalies
        if cust["ring_id"] >= 0 and rng.random() < 0.45:
            amount = round(rng.uniform(8000, 48000), 2)
        elif rng.random() < 0.08:
            amount = round(rng.uniform(12000, 50000), 2)
        else:
            mode = p_min + (p_max - p_min) * 0.25
            amount = round(float(np_rng.triangular(p_min, mode, p_max)), 2)

        payment_method = str(np_rng.choice(pm_keys, p=pm_probs))
        # High-propensity accounts gravitate slightly toward COD on high-value orders
        if cust["ring_id"] >= 0 and amount > 5000 and rng.random() < 0.45:
            payment_method = "COD"

        ts_dt = base_start + datetime.timedelta(seconds=t_sec)
        hour = ts_dt.hour
        time_of_day = (
            "morning" if 6 <= hour < 12 else
            "afternoon" if 12 <= hour < 17 else
            "evening" if 17 <= hour < 21 else
            "night"
        )

        discount = 0.0
        if rng.random() < 0.30 or category in ("fashion_clothing", "fashion_footwear"):
            discount = round(rng.uniform(5, 58), 1)

        basket_multi_hv = rng.random() < 0.09

        # Occasional device switch for normal users
        dev_fp = cust["device_fingerprint"]
        ip_addr = cust["ip_address"]
        if cust["ring_id"] < 0 and rng.random() < 0.05:
            dev_fp = _generate_unique_device(rng)

        # Compute causal behavioral features at timestamp t_sec BEFORE recording current tx
        prev_times = cust_tx_times.get(cid, [])
        tx_1h = sum(1 for pt in reversed(prev_times) if pt >= t_sec - 3600.0)
        tx_24h = sum(1 for pt in reversed(prev_times) if pt >= t_sec - 86400.0)
        prior_cnt = cust_amt_cnt.get(cid, 0)
        prior_mean = (cust_amt_sum.get(cid, 0.0) / prior_cnt) if prior_cnt > 0 else amount
        amt_ratio = min(20.0, amount / max(1.0, prior_mean))
        is_first_order = (prior_cnt == 0)

        dev_users = len(device_seen_users.get(dev_fp, set()))
        ip_users = len(ip_seen_users.get(ip_addr, set()))

        # ─── Continuous Non-Linear Latent Fraud Risk Logit ───────────
        # Smooth probabilistic boundary rather than binary threshold steps
        logit = -3.6
        logit += 3.2 * (cust["return_rate"] - 0.12)
        logit += 0.55 * min(5, cust["dispute_count"])
        logit += 1.15 * max(0.0, (25.0 - cust["account_age_days"]) / 25.0) * math.log1p(amount / 1000.0) * 0.45
        if payment_method == "COD":
            logit += 0.70
            if category in HIGH_RISK_CATEGORIES:
                logit += 0.95
            if amount > 10000:
                logit += 0.85
        logit += 0.75 * min(4, tx_1h)
        logit += 0.35 * min(5, tx_24h)
        logit += 0.45 * max(0.0, math.log1p(max(0.0, amt_ratio - 1.5)))
        logit += 0.65 * max(0, dev_users - 1)
        logit += 0.35 * max(0, ip_users - 1)
        if discount > 35.0 and amount > 3500:
            logit += 0.85
        if is_first_order and cust["tier"] == "Tier3" and amount > 5000:
            logit += 0.95
        if basket_multi_hv:
            logit += 0.50
        if time_of_day == "night":
            logit += 0.30

        # Add latent unobserved noise (stealth fraudsters & innocent risky orders)
        logit += float(np_rng.normal(0.0, 0.75))
        prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, logit))))
        is_fraud = rng.random() < prob

        # Commit event into simulator causal trackers
        cust_tx_times.setdefault(cid, []).append(t_sec)
        cust_amt_sum[cid] = cust_amt_sum.get(cid, 0.0) + amount
        cust_amt_cnt[cid] = prior_cnt + 1
        device_seen_users.setdefault(dev_fp, set()).add(cid)
        ip_seen_users.setdefault(ip_addr, set()).add(cid)

        partner = rng.choice(DELIVERY_PARTNERS)
        tracking_id = f"{partner[:3].upper()}-{rng.randint(10000000, 99999999)}"
        delivery_date = ts_dt + datetime.timedelta(days=rng.randint(1, 7))

        rows.append({
            "transaction_id": str(uuid.UUID(int=rng.getrandbits(128))),
            "customer_id": cid,
            "merchant_id": rng.choice(MERCHANT_NAMES),
            "order_amount": amount,
            "product_category": category,
            "payment_method": payment_method,
            "city_tier": cust["tier"],
            "discount_percentage": discount,
            "time_of_day": time_of_day,
            "basket_has_multiple_high_value": basket_multi_hv,
            "is_fraud": bool(is_fraud),
            "fraud_type": "return_or_ring_fraud" if is_fraud else None,
            "tracking_id": tracking_id,
            "delivery_partner": partner,
            "delivery_date": delivery_date.strftime("%Y-%m-%d"),
            "delivery_confirmed": rng.random() < 0.90,
            "otp_verified": rng.random() < 0.80,
            "ip_address": ip_addr,
            "device_fingerprint": dev_fp,
            "timestamp": ts_dt,
            "timestamp_sec": round(t_sec, 3),
            "customer_return_rate": cust["return_rate"],
            "customer_dispute_count": cust["dispute_count"],
            "customer_account_age_days": cust["account_age_days"],
            "is_first_order": is_first_order,
        })

    df = pd.DataFrame(rows).sort_values("timestamp_sec", kind="mergesort").reset_index(drop=True)
    actual_fraud_rate = df["is_fraud"].mean()
    print(f"Generated {len(df):,} chronological transactions | Fraud rate: {actual_fraud_rate:.1%}")
    return df


def generate_chargebacks(transactions_df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate chargebacks for ~30% of fraud transactions."""
    rng = random.Random(seed)
    fraud_txns = transactions_df[transactions_df["is_fraud"] == True]
    cb_txns = fraud_txns.sample(frac=0.3, random_state=seed)

    reason_code_keys = list(REASON_CODES.keys())
    chargebacks = []

    for _, txn in cb_txns.iterrows():
        reason_code = rng.choice(reason_code_keys)
        txn_time = pd.Timestamp(txn["timestamp"])
        filed_date = txn_time + datetime.timedelta(days=rng.randint(5, 30))

        chargebacks.append({
            "chargeback_id": str(uuid.UUID(int=rng.getrandbits(128))),
            "transaction_id": txn["transaction_id"],
            "order_id": f"ORD-{rng.randint(100000, 999999)}",
            "reason_code": reason_code,
            "amount": txn["order_amount"],
            "merchant_name": txn["merchant_id"],
            "status": "OPEN",
            "filed_at": filed_date,
        })

    df = pd.DataFrame(chargebacks)
    print(f"Generated {len(df):,} chargebacks from {len(fraud_txns):,} fraud transactions")
    return df


def generate_to_csv(num_transactions: int = TOTAL_TRANSACTIONS) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate all data and save to CSV files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating customers...")
    customers = generate_customers()
    print("Generating chronological transactions...")
    transactions = generate_transactions(customers, num_transactions=num_transactions)
    print("Generating chargebacks...")
    chargebacks = generate_chargebacks(transactions)

    customers.to_csv(str(DATA_DIR / "customers.csv"), index=False)
    transactions.to_csv(str(DATA_DIR / "transactions.csv"), index=False)
    chargebacks.to_csv(str(DATA_DIR / "chargebacks.csv"), index=False)
    print(f"Data saved to {DATA_DIR}")
    return customers, transactions, chargebacks


def get_train_test_split() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load transactions and return chronological train/test split."""
    csv_path = str(DATA_DIR / "transactions.csv")
    try:
        transactions = pd.read_csv(csv_path)
    except FileNotFoundError:
        _, transactions, _ = generate_to_csv()

    transactions = transactions.sort_values("timestamp_sec" if "timestamp_sec" in transactions.columns else "timestamp").reset_index(drop=True)
    split_idx = int(len(transactions) * (1.0 - TEST_SPLIT))
    X = transactions.drop(columns=["is_fraud"])
    y = transactions["is_fraud"]
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]
