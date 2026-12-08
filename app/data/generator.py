"""
RiskCheck — Synthetic Data Generator
Generates 10,000 realistic Indian e-commerce transactions with fraud labels.
"""
import os
import sys
import random
import uuid
import datetime
from typing import Tuple

import numpy as np
import pandas as pd
from faker import Faker
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from app.config import (
    RANDOM_SEED, PRODUCT_CATEGORIES, PAYMENT_METHODS, CITY_TIERS,
    REASON_CODES, HIGH_RISK_CATEGORIES, TOTAL_TRANSACTIONS, FRAUD_RATE,
    TEST_SPLIT, DATA_DIR
)
from app.data.seed_data import (
    MERCHANT_NAMES, CITIES, PINCODES, DELIVERY_PARTNERS,
    IP_ADDRESS_RANGES, DEVICE_FINGERPRINT_PATTERNS, CATEGORY_PRICE_RANGES,
)

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
fake = Faker('en_IN')
Faker.seed(RANDOM_SEED)

# Map config categories to price ranges (config uses lowercase, seed_data uses title case)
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


def _generate_ip() -> str:
    template = random.choice(IP_ADDRESS_RANGES)
    return template.format(random.randint(1, 254), random.randint(1, 254))


def _generate_device_fp() -> str:
    pattern = random.choice(DEVICE_FINGERPRINT_PATTERNS)
    os_name = random.choice(pattern["os"])
    browser = random.choice(pattern["browser"])
    device_type = random.choice(pattern["type"])
    return f"{os_name}-{browser}-{device_type}"


def generate_customers(num_customers: int = 2000) -> pd.DataFrame:
    """Generate synthetic customer profiles."""
    customers = []
    for _ in range(num_customers):
        tier = np.random.choice(list(CITY_TIERS.keys()), p=list(CITY_TIERS.values()))
        city = random.choice(CITIES.get(tier, ["Unknown"]))

        account_age_days = random.randint(1, 1000)
        return_rate = round(np.random.beta(a=1.5, b=8), 3)  # Skewed low
        dispute_count = 0

        # 12% of customers are high-fraud-propensity
        if random.random() < 0.12:
            return_rate = round(random.uniform(0.35, 0.85), 3)
            account_age_days = random.randint(1, 21)
            dispute_count = random.randint(2, 8)

        # 15% of customers are moderate risk
        elif random.random() < 0.15:
            return_rate = round(random.uniform(0.15, 0.45), 3)
            dispute_count = random.randint(1, 3)
            account_age_days = random.randint(5, 60)

        customers.append({
            "customer_id": str(uuid.uuid4()),
            "email_hash": fake.sha256()[:16],
            "return_rate": return_rate,
            "dispute_count": dispute_count,
            "account_age_days": account_age_days,
            "city": city,
            "tier": tier,
            "ip_address": _generate_ip(),
            "device_fingerprint": _generate_device_fp(),
        })

    return pd.DataFrame(customers)


def generate_transactions(
    customers_df: pd.DataFrame,
    num_transactions: int = TOTAL_TRANSACTIONS
) -> pd.DataFrame:
    """Generate synthetic transactions with fraud labels."""
    transactions = []

    cat_list = PRODUCT_CATEGORIES
    pm_keys = list(PAYMENT_METHODS.keys())
    pm_probs = list(PAYMENT_METHODS.values())
    pm_probs = [p / sum(pm_probs) for p in pm_probs]  # Normalize

    # Track per-customer order counts for velocity
    customer_order_count = {}

    for i in range(num_transactions):
        customer = customers_df.iloc[random.randint(0, len(customers_df) - 1)]
        cid = customer["customer_id"]
        customer_order_count[cid] = customer_order_count.get(cid, 0) + 1

        # Category
        category = random.choice(cat_list)
        price_min, price_max = _PRICE_RANGES.get(category, (500, 5000))

        # Amount — long tail distribution
        if random.random() < 0.08:
            amount = round(random.uniform(15000, 50000), 2)
        else:
            mode = price_min + (price_max - price_min) * 0.25
            amount = round(float(np.random.triangular(price_min, mode, price_max)), 2)

        # Payment method
        payment_method = np.random.choice(pm_keys, p=pm_probs)

        # Time
        days_ago = random.randint(0, 365)
        hour = int(np.random.normal(loc=15, scale=4)) % 24
        minute = random.randint(0, 59)
        base_date = datetime.datetime.now() - datetime.timedelta(days=365)
        timestamp = base_date + datetime.timedelta(days=days_ago, hours=hour, minutes=minute)

        time_of_day = (
            "morning" if 6 <= hour < 12 else
            "afternoon" if 12 <= hour < 17 else
            "evening" if 17 <= hour < 21 else
            "night"
        )

        # Discount
        discount = 0.0
        if random.random() < 0.3 or category in ["fashion_clothing", "fashion_footwear"]:
            discount = round(random.uniform(5, 55), 1)

        is_first_order = (customer_order_count[cid] == 1)
        basket_multi_hv = random.random() < 0.08

        # ─── Fraud Label Injection ───────────────────────────────
        fraud_conditions = 0

        if customer["return_rate"] > 0.35:
            fraud_conditions += 1

        if customer["account_age_days"] < 18 and amount > 4000:
            fraud_conditions += 1

        if payment_method == "COD" and category in HIGH_RISK_CATEGORIES:
            fraud_conditions += 1

        if customer_order_count[cid] > 5:  # High velocity
            fraud_conditions += 1

        if discount > 38 and amount > 4000:
            fraud_conditions += 1

        if is_first_order and amount > 6000 and customer["tier"] == "Tier3":
            fraud_conditions += 1

        if customer["dispute_count"] >= 3:
            fraud_conditions += 1

        if payment_method == "COD" and amount > 10000:
            fraud_conditions += 1

        is_fraud = fraud_conditions >= 2

        # Add noise: 1.5% random fraud, 15% false negatives to bring rate toward 20%
        if not is_fraud and random.random() < 0.015:
            is_fraud = True
        elif is_fraud and random.random() < 0.15:
            is_fraud = False

        # Delivery metadata
        partner = random.choice(DELIVERY_PARTNERS)
        tracking_id = f"{partner[:3].upper()}-{random.randint(10000000, 99999999)}"
        delivery_days = random.randint(1, 7)
        delivery_date = timestamp + datetime.timedelta(days=delivery_days)
        otp_verified = random.random() < 0.80
        delivery_confirmed = random.random() < 0.90

        transactions.append({
            "transaction_id": str(uuid.uuid4()),
            "customer_id": cid,
            "merchant_id": random.choice(MERCHANT_NAMES),
            "order_amount": amount,
            "product_category": category,
            "payment_method": payment_method,
            "city_tier": customer["tier"],
            "discount_percentage": discount,
            "time_of_day": time_of_day,
            "basket_has_multiple_high_value": basket_multi_hv,
            "is_fraud": is_fraud,
            "fraud_type": "return_fraud" if is_fraud else None,
            "tracking_id": tracking_id,
            "delivery_partner": partner,
            "delivery_date": delivery_date.strftime("%Y-%m-%d"),
            "delivery_confirmed": delivery_confirmed,
            "otp_verified": otp_verified,
            "ip_address": customer["ip_address"],
            "device_fingerprint": customer["device_fingerprint"],
            "timestamp": timestamp,
            # Customer features (denormalized for easy scoring)
            "customer_return_rate": customer["return_rate"],
            "customer_dispute_count": customer["dispute_count"],
            "customer_account_age_days": customer["account_age_days"],
            "is_first_order": is_first_order,
        })

    df = pd.DataFrame(transactions)

    # Report fraud rate
    actual_fraud_rate = df["is_fraud"].mean()
    print(f"📊 Generated {len(df)} transactions | Fraud rate: {actual_fraud_rate:.1%}")

    return df


def generate_chargebacks(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Generate chargebacks for ~30% of fraud transactions."""
    fraud_txns = transactions_df[transactions_df["is_fraud"] == True]
    cb_txns = fraud_txns.sample(frac=0.3, random_state=RANDOM_SEED)

    reason_code_keys = list(REASON_CODES.keys())
    chargebacks = []

    for _, txn in cb_txns.iterrows():
        reason_code = random.choice(reason_code_keys)
        txn_time = txn["timestamp"]
        if isinstance(txn_time, str):
            txn_time = pd.Timestamp(txn_time)
        filed_date = txn_time + datetime.timedelta(days=random.randint(5, 30))

        chargebacks.append({
            "chargeback_id": str(uuid.uuid4()),
            "transaction_id": txn["transaction_id"],
            "order_id": f"ORD-{random.randint(100000, 999999)}",
            "reason_code": reason_code,
            "amount": txn["order_amount"],
            "merchant_name": txn["merchant_id"],
            "status": "OPEN",
            "filed_at": filed_date,
        })

    df = pd.DataFrame(chargebacks)
    print(f"📋 Generated {len(df)} chargebacks from {len(fraud_txns)} fraud transactions")
    return df


def generate_to_csv() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate all data and save to CSV files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("👥 Generating customers...")
    customers = generate_customers()
    print("💳 Generating transactions...")
    transactions = generate_transactions(customers)
    print("⚠️  Generating chargebacks...")
    chargebacks = generate_chargebacks(transactions)

    customers.to_csv(str(DATA_DIR / "customers.csv"), index=False)
    transactions.to_csv(str(DATA_DIR / "transactions.csv"), index=False)
    chargebacks.to_csv(str(DATA_DIR / "chargebacks.csv"), index=False)

    print(f"✅ Data saved to {DATA_DIR}")
    return customers, transactions, chargebacks


def get_train_test_split() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load transactions and return train/test split."""
    csv_path = str(DATA_DIR / "transactions.csv")
    try:
        transactions = pd.read_csv(csv_path)
    except FileNotFoundError:
        _, transactions, _ = generate_to_csv()

    X = transactions.drop(columns=["is_fraud"])
    y = transactions["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, stratify=y, random_state=RANDOM_SEED
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    generate_to_csv()
