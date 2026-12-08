"""
Zero-Leakage Invariant Tests for RiskCheck.
Proves strictly that mutating or appending future rows NEVER changes
feature vectors extracted for earlier timestamps (online & offline parity).
"""
import numpy as np
import pandas as pd

from app.core.feature_store import CausalFeatureStore
from app.ml.datasets import LEAKY_IEEE_COLUMNS, split_chronological_4way
from app.ml.features import compute_causal_entity_fanout, compute_vectorized_causal_entity_stats


def test_causal_feature_store_invariant_to_future_events():
    base_events = [
        {"customer_id": "u1", "amount": 500.0, "timestamp_sec": 1000.0, "device_fingerprint": "devA", "ip_address": "1.1.1.1"},
        {"customer_id": "u1", "amount": 1500.0, "timestamp_sec": 1500.0, "device_fingerprint": "devA", "ip_address": "1.1.1.1"},
        {"customer_id": "u2", "amount": 300.0, "timestamp_sec": 2000.0, "device_fingerprint": "devA", "ip_address": "2.2.2.2"},
    ]

    store_clean = CausalFeatureStore()
    feats_clean = [store_clean.extract_and_commit(**ev, commit=True) for ev in base_events]

    # Same prefix followed by extreme attack burst in the future
    future_events = base_events + [
        {"customer_id": "u1", "amount": 99999.0, "timestamp_sec": 2500.0, "device_fingerprint": "devA", "ip_address": "1.1.1.1"},
        {"customer_id": "u3", "amount": 50000.0, "timestamp_sec": 2600.0, "device_fingerprint": "devA", "ip_address": "1.1.1.1"},
        {"customer_id": "u4", "amount": 50000.0, "timestamp_sec": 2700.0, "device_fingerprint": "devA", "ip_address": "1.1.1.1"},
    ]
    store_with_future = CausalFeatureStore()
    feats_with_future = [store_with_future.extract_and_commit(**ev, commit=True) for ev in future_events]

    for i in range(len(base_events)):
        assert feats_clean[i] == feats_with_future[i], f"Future leakage at event {i}"

    # Verify causal ring & velocity signals accumulate accurately forward in time
    assert feats_with_future[0].prior_customer_tx_count == 0
    assert feats_with_future[1].prior_customer_tx_count == 1
    assert feats_with_future[1].tx_count_1h == 1
    assert feats_with_future[1].amt_ratio_to_user_avg == 3.0
    assert feats_with_future[2].device_distinct_users_all == 1  # u1 used devA prior to u2
    assert feats_with_future[5].device_distinct_users_all == 3  # u1, u2, u3 prior to u4


def test_vectorized_causal_features_match_streaming_store_and_have_no_future_leakage():
    rows = [
        {"entity": "c1", "ts": 100.0, "amt": 100.0, "dev": "d1"},
        {"entity": "c2", "ts": 200.0, "amt": 200.0, "dev": "d1"},
        {"entity": "c1", "ts": 400.0, "amt": 400.0, "dev": "d1"},
        {"entity": "c1", "ts": 5000.0, "amt": 500.0, "dev": "d2"},
    ]
    df1 = pd.DataFrame(rows)
    df2 = pd.DataFrame(rows + [
        {"entity": "c1", "ts": 5100.0, "amt": 99999.0, "dev": "d1"},
        {"entity": "c3", "ts": 5200.0, "amt": 99999.0, "dev": "d1"},
    ])

    v1 = compute_vectorized_causal_entity_stats(df1, "entity", "ts", "amt", "card")
    v2 = compute_vectorized_causal_entity_stats(df2, "entity", "ts", "amt", "card").iloc[:len(df1)]
    pd.testing.assert_frame_equal(v1, v2)

    fan1 = compute_causal_entity_fanout(df1, "dev", "entity")
    fan2 = compute_causal_entity_fanout(df2, "dev", "entity")[:len(df1)]
    np.testing.assert_array_equal(fan1, fan2)


def test_chronological_4way_split_strictly_monotonic():
    df = pd.DataFrame({"ts": [50, 10, 40, 20, 30, 80, 70, 60, 100, 90], "val": range(10)})
    splits = split_chronological_4way(df, "ts", ratios=(0.5, 0.2, 0.1, 0.2))
    assert splits.train["ts"].max() < splits.val_early["ts"].min()
    assert splits.val_early["ts"].max() < splits.val_calib["ts"].min()
    assert splits.val_calib["ts"].max() < splits.test_oot["ts"].min()


def test_leaky_ieee_columns_registry_non_empty():
    assert "card1_historical_fraud_rate" in LEAKY_IEEE_COLUMNS
    assert "email_historical_fraud_rate" in LEAKY_IEEE_COLUMNS
    assert "card1_txn_count" in LEAKY_IEEE_COLUMNS


def test_online_scalar_features_match_offline_dataframe_transform():
    from app.core.risk_scorer import RiskScorer
    from app.ml.features import build_checkout_feature_matrix
    from app.models.schemas import RiskScoreRequest

    store = CausalFeatureStore()
    req = RiskScoreRequest(
        transaction_id="PARITY-1",
        customer_id="cust-parity-1",
        order_amount=14500.0,
        product_category="electronics",
        payment_method="COD",
        customer_return_rate=0.42,
        customer_dispute_count=2,
        customer_account_age_days=12,
        delivery_pincode_tier="Tier3",
        time_of_day="night",
        basket_has_multiple_high_value=True,
        discount_percentage=35.0,
        device_fingerprint="dev-p1",
        customer_ip="10.0.0.1",
        timestamp_sec=5000.0,
    )
    causal = store.extract_and_commit(
        customer_id=req.customer_id,
        amount=req.order_amount,
        timestamp_sec=req.timestamp_sec,
        device_fingerprint=req.device_fingerprint,
        ip_address=req.customer_ip,
        commit=True,
    ).to_dict()

    scorer = RiskScorer(feature_store=store)
    online_dict = scorer._build_aligned_feature_dict(req, causal)

    offline_df = build_checkout_feature_matrix(
        pd.DataFrame([{
            "order_amount": req.order_amount,
            "payment_method": req.payment_method,
            "product_category": req.product_category,
            "city_tier": req.delivery_pincode_tier,
            "time_of_day": req.time_of_day,
            "customer_return_rate": req.customer_return_rate,
            "customer_dispute_count": req.customer_dispute_count,
            "customer_account_age_days": req.customer_account_age_days,
            "discount_percentage": req.discount_percentage,
            "basket_has_multiple_high_value": req.basket_has_multiple_high_value,
            **causal,
        }]),
        online_parity_mode=True,
    )

    for col in offline_df.columns:
        assert np.isclose(online_dict[col], float(offline_df.iloc[0][col]), atol=1e-4), f"Parity mismatch on {col}"


def test_ordered_target_encoder_never_uses_own_or_future_labels():
    from app.ml.features import TrainOnlyBayesianEncoder

    df_a = pd.DataFrame({"cat": ["x", "x", "x", "y", "x"], "is_fraud": [1, 0, 1, 0, 0]})
    # Flip row 2's own label AND row 4's future label — rows 0, 1, 2 MUST remain unchanged at row 2!
    df_b = pd.DataFrame({"cat": ["x", "x", "x", "y", "x"], "is_fraud": [1, 0, 0, 0, 1]})

    enc_a = TrainOnlyBayesianEncoder(cols=["cat"], smoothing=10.0)
    enc_b = TrainOnlyBayesianEncoder(cols=["cat"], smoothing=10.0)

    out_a = enc_a.fit_transform_causal_train(df_a)
    out_b = enc_b.fit_transform_causal_train(df_b)

    # Rows 0, 1, 2 only depend on labels strictly BEFORE them (rows < i)
    pd.testing.assert_frame_equal(out_a.iloc[:3], out_b.iloc[:3])


