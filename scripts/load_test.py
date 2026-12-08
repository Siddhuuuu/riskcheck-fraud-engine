"""
RiskCheck — Concurrent Async HTTP Load & Tail Latency Benchmark
Measures real end-to-end Throughput (RPS) and P50 / P95 / P99 latency
against the live FastAPI POST /api/score endpoint.

Usage:
  python scripts/load_test.py --requests 400 --concurrency 16
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import httpx
import numpy as np

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import ARTIFACTS_DIR


def _make_payload(idx: int, base_ts: float) -> dict:
    cats = ["electronics", "mobile_phones", "fashion_clothing", "books", "home_appliances"]
    pms = ["COD", "UPI", "credit_card", "debit_card"]
    tiers = ["Tier1", "Tier2", "Tier3"]
    return {
        "transaction_id": f"LOAD-{idx:06d}",
        "customer_id": f"cust-load-{idx % 40}",
        "order_amount": round(random.uniform(300.0, 28000.0), 2),
        "product_category": random.choice(cats),
        "payment_method": random.choice(pms),
        "customer_return_rate": round(random.uniform(0.0, 0.65), 3),
        "customer_dispute_count": random.randint(0, 4),
        "customer_account_age_days": random.randint(2, 600),
        "delivery_pincode_tier": random.choice(tiers),
        "time_of_day": random.choice(["morning", "afternoon", "evening", "night"]),
        "basket_has_multiple_high_value": random.random() < 0.15,
        "discount_percentage": round(random.uniform(0.0, 50.0), 1),
        "device_fingerprint": f"dev-load-{idx % 18}",
        "customer_ip": f"103.21.244.{(idx % 12) + 10}",
        "timestamp_sec": base_ts + idx * 0.5,
        "enable_llm_review": False,
        "commit_to_feature_store": True,
    }


async def run_load_test(base_url: str, total_requests: int, concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    server_inf_ms: list[float] = []
    errors = 0
    base_ts = time.time()

    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=30.0, trust_env=False) as client:
        # Warmup check
        r_health = await client.get("/api/health")
        r_health.raise_for_status()
        health_info = r_health.json()

        async def one_call(idx: int):
            nonlocal errors
            payload = _make_payload(idx, base_ts)
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post("/api/score", json=payload)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        latencies_ms.append(dt_ms)
                        server_inf_ms.append(float(resp.json().get("inference_time_ms", 0.0)))
                    else:
                        errors += 1
                except Exception:
                    errors += 1

        t_all0 = time.perf_counter()
        await asyncio.gather(*(one_call(i) for i in range(total_requests)))
        total_sec = time.perf_counter() - t_all0

    arr = np.asarray(latencies_ms, dtype=float)
    srv = np.asarray(server_inf_ms, dtype=float) if server_inf_ms else np.array([0.0])

    report = {
        "target_url": base_url,
        "ml_model_version": health_info.get("ml_model_version"),
        "total_requests": total_requests,
        "successful_requests": len(latencies_ms),
        "failed_requests": errors,
        "concurrency": concurrency,
        "wall_time_sec": round(total_sec, 3),
        "throughput_rps": round(len(latencies_ms) / max(1e-6, total_sec), 2),
        "e2e_http_latency_ms": {
            "mean": round(float(np.mean(arr)), 2) if len(arr) else 0.0,
            "p50": round(float(np.percentile(arr, 50)), 2) if len(arr) else 0.0,
            "p95": round(float(np.percentile(arr, 95)), 2) if len(arr) else 0.0,
            "p99": round(float(np.percentile(arr, 99)), 2) if len(arr) else 0.0,
            "max": round(float(np.max(arr)), 2) if len(arr) else 0.0,
        },
        "stage1_model_latency_ms": {
            "mean": round(float(np.mean(srv)), 2),
            "p50": round(float(np.percentile(srv, 50)), 2),
            "p95": round(float(np.percentile(srv, 95)), 2),
            "p99": round(float(np.percentile(srv, 99)), 2),
        },
    }

    print("\n" + "=" * 72)
    print(f"RISKCHECK CONCURRENT HTTP LOAD TEST (N={total_requests}, Concurrency={concurrency})")
    print("=" * 72)
    print(f"Model:          {report['ml_model_version']}")
    print(f"Throughput:     {report['throughput_rps']} req/sec | Errors: {errors}")
    print(f"E2E HTTP (ms):  P50={report['e2e_http_latency_ms']['p50']} | P95={report['e2e_http_latency_ms']['p95']} | P99={report['e2e_http_latency_ms']['p99']}")
    print(f"Stage 1 (ms):   P50={report['stage1_model_latency_ms']['p50']} | P95={report['stage1_model_latency_ms']['p95']} | P99={report['stage1_model_latency_ms']['p99']}")
    print("=" * 72)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "load_test_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RiskCheck Concurrent HTTP Load Test")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Running FastAPI base URL")
    parser.add_argument("--requests", type=int, default=400, help="Total POST /api/score requests")
    parser.add_argument("--concurrency", type=int, default=16, help="Max concurrent workers")
    args = parser.parse_args()
    asyncio.run(run_load_test(args.url, args.requests, args.concurrency))
