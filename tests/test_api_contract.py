"""
End-to-End FastAPI Contract & Causal Integration Tests.
"""
from fastapi.testclient import TestClient

from app.main import app


def test_health_and_root_endpoints():
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["name"] == "RiskCheck"

        r_ui = client.get("/ui")
        assert r_ui.status_code == 200
        assert "text/html" in r_ui.headers.get("content-type", "") or "detail" in r_ui.json()

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "healthy"
        assert "llm_circuit_breaker" in body
        assert "feature_store_events" in body


def test_score_and_causal_velocity_progression():
    with TestClient(app) as client:
        base_payload = {
            "transaction_id": "TEST-CAUSAL-1",
            "customer_id": "cust-ring-test-999",
            "order_amount": 18000.0,
            "product_category": "mobile_phones",
            "payment_method": "COD",
            "customer_return_rate": 0.45,
            "customer_dispute_count": 2,
            "customer_account_age_days": 5,
            "delivery_pincode_tier": "Tier3",
            "time_of_day": "night",
            "basket_has_multiple_high_value": True,
            "discount_percentage": 45.0,
            "device_fingerprint": "device-test-ring-999",
            "customer_ip": "103.21.244.99",
            "timestamp_sec": 1000000.0,
            "enable_llm_review": False,
        }
        r1 = client.post("/api/score", json=base_payload)
        assert r1.status_code == 200
        d1 = r1.json()
        assert 0 <= d1["risk_score"] <= 100
        assert d1["causal_signals"]["tx_count_1h"] >= 0
        assert d1["top_reasons"]

        # Second order within 60s from another customer on the exact same device & IP
        second_payload = {
            **base_payload,
            "transaction_id": "TEST-CAUSAL-2",
            "customer_id": "cust-ring-test-888",
            "timestamp_sec": 1000060.0,
        }
        r2 = client.post("/api/score", json=second_payload)
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["causal_signals"]["device_distinct_users_all"] >= 1
        assert d2["causal_signals"]["ip_distinct_users_all"] >= 1


def test_dispute_endpoint_returns_grounded_letter():
    with TestClient(app) as client:
        payload = {
            "transaction_id": "TXN-CONTRACT-1",
            "order_id": "ORD-CONTRACT-1",
            "reason_code": "4855",
            "merchant_name": "Metro Electronics",
            "order_amount": 14999.0,
            "product_category": "electronics",
            "payment_method": "credit_card",
            "delivery_tracking_id": "BLD-44556677",
            "delivery_confirmed": True,
            "delivery_otp_verified": True,
            "customer_ip": "49.206.10.12",
            "device_fingerprint": "iOS-Safari-Mobile",
            "customer_login_post_delivery": True,
            "return_requested": False,
        }
        r = client.post("/api/dispute", json=payload)
        assert r.status_code == 200
        d = r.json()
        assert d["network"] == "Visa"
        assert d["groundedness_passed"] is True
        assert d["evidence_citation_rate"] == 1.0
        assert "BLD-44556677" in d["dispute_letter"]


def test_transactions_single_join_endpoint():
    with TestClient(app) as client:
        r = client.get("/api/transactions?limit=5")
        assert r.status_code == 200
        assert isinstance(r.json(), list)


def test_calibrated_cascade_routes_borderline_cod_and_blocks_high_risk():
    with TestClient(app) as client:
        # Clean legitimate order stays LOW (< 25) and never calls Stage 2 LLM
        clean = {
            "transaction_id": "TEST-CLEAN-1",
            "customer_id": "cust-clean-100",
            "order_amount": 800.0,
            "product_category": "books",
            "payment_method": "UPI",
            "customer_account_age_days": 400,
            "first_order": False,
            "delivery_pincode_tier": "Tier1",
            "time_of_day": "afternoon",
            "enable_llm_review": False,
            "commit_to_feature_store": False,
        }
        r_clean = client.post("/api/score", json=clean).json()
        assert r_clean["risk_band"] == "LOW"
        assert r_clean["risk_score"] < 25

        # High-value guest COD Tier-3 electronics night order falls in MEDIUM [25, 61]
        borderline = {
            "transaction_id": "TEST-BORDERLINE-1",
            "customer_id": "cust-guest-100",
            "order_amount": 18500.0,
            "product_category": "electronics",
            "payment_method": "COD",
            "customer_account_age_days": 5,
            "first_order": True,
            "delivery_pincode_tier": "Tier3",
            "time_of_day": "night",
            "enable_llm_review": False,
            "commit_to_feature_store": False,
        }
        r_mid = client.post("/api/score", json=borderline).json()
        assert r_mid["risk_band"] == "MEDIUM"
        assert 25 <= r_mid["risk_score"] <= 61

        # High return rate + prior dispute reaches CRITICAL (>= 78) auto-block tier
        high_risk = {
            **borderline,
            "transaction_id": "TEST-CRITICAL-1",
            "customer_return_rate": 0.38,
            "customer_dispute_count": 1,
        }
        r_crit = client.post("/api/score", json=high_risk).json()
        assert r_crit["risk_band"] == "CRITICAL"
        assert r_crit["risk_score"] >= 78


def test_lazy_matplotlib_and_idempotent_empty_db_seeding(tmp_path, monkeypatch):
    import importlib
    import sys
    import app.ml.evaluator as evaluator_mod
    import app.models.database as db_mod
    from app.api.routes import ensure_db_seeded

    # Prove evaluator module loads cleanly even when matplotlib is absent (Render prod)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    reloaded = importlib.reload(evaluator_mod)
    assert hasattr(reloaded, "evaluate_predictions")

    temp_db = tmp_path / "cold_boot.db"
    monkeypatch.setattr(db_mod, "DB_PATH", temp_db)
    monkeypatch.setattr(db_mod, "_engine", None)
    monkeypatch.setattr(db_mod, "_SessionLocal", None)
    monkeypatch.setattr(db_mod, "_engine_path", None)

    db_mod.init_db()
    first_seeded = ensure_db_seeded(num_customers=40, num_transactions=100)
    second_seeded = ensure_db_seeded(num_customers=40, num_transactions=100)

    assert first_seeded is True
    assert second_seeded is False
    # Cleanly restore module state & cached singleton engine
    monkeypatch.undo()
    importlib.reload(evaluator_mod)
    db_mod._engine = None
    db_mod._SessionLocal = None
    db_mod._engine_path = None
