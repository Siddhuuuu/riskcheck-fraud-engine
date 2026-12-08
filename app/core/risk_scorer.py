"""
RiskCheck — Two-Stage Cascade Fraud & Return Risk Scorer
Stage 1 (Hot Path, < 2 ms): CausalFeatureStore + Calibrated XGBoost/LightGBM Ensemble + Exact TreeSHAP
Stage 2 (Gray Zone): Circuit-breaker-protected LLM analyst review for borderline scores (0.25 - 0.70)
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import (
    ARTIFACTS_DIR,
    AVG_ORDER_VALUE,
    CASCADE_GRAY_ZONE_HIGH,
    CASCADE_GRAY_ZONE_LOW,
    HIGH_RISK_CATEGORIES,
    RISK_ACTIONS,
    RISK_SCORER_MODEL,
    RISK_SCORE_TIMEOUT_SEC,
    RISK_THRESHOLDS,
)
from app.core.feature_store import CausalFeatureStore
from app.core.llm_client import LLMGateway
from app.core.prompts import RISK_SCORER_SYSTEM_PROMPT, RISK_SCORER_USER_PROMPT
from app.ml.trainer import RiskModelBundle, format_shap_reasons
from app.models.schemas import RiskBand, RiskScoreRequest, RiskScoreResponse

logger = logging.getLogger(__name__)


class RiskScorer:
    """Two-stage cascade risk scorer combining calibrated ML + causal streaming state + optional LLM."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        bundle_path: Optional[Path] = None,
        feature_store: Optional[CausalFeatureStore] = None,
        llm_gateway: Optional[LLMGateway] = None,
    ) -> None:
        self.model_name = model_name or RISK_SCORER_MODEL
        self.bundle_path = Path(bundle_path) if bundle_path else (ARTIFACTS_DIR / "checkout_risk_bundle.joblib")
        self.feature_store = feature_store or CausalFeatureStore()
        self.llm_gateway = llm_gateway or LLMGateway()
        self.bundle: Optional[RiskModelBundle] = None
        self.reload_model()

    def reload_model(self) -> bool:
        """Load trained calibrated ensemble artifact from disk if available."""
        if self.bundle_path.exists():
            try:
                self.bundle = RiskModelBundle.load(self.bundle_path)
                logger.info("Loaded trained ML bundle %s from %s", self.bundle.model_version, self.bundle_path)
                return True
            except Exception as exc:
                logger.warning("Failed to load ML bundle from %s: %s", self.bundle_path, exc)
                self.bundle = None
        return False

    def _build_aligned_feature_dict(self, request: RiskScoreRequest, causal_dict: dict) -> dict[str, float]:
        """Fast pure-scalar feature builder (100% parity with build_checkout_feature_matrix, zero pandas overhead)."""
        prior_30d = causal_dict["tx_count_30d"]
        if request.orders_last_30_days is not None and request.orders_last_30_days > prior_30d:
            tx_24h = float(max(causal_dict["tx_count_24h"], min(request.orders_last_30_days, 5)))
            tx_1h = float(causal_dict["tx_count_1h"])
        else:
            tx_24h = float(causal_dict["tx_count_24h"])
            tx_1h = float(causal_dict["tx_count_1h"])

        first_seen = (
            1.0 if (request.first_order is True and causal_dict["prior_customer_tx_count"] == 0)
            else 0.0 if request.first_order is False
            else float(causal_dict["is_first_seen_customer"])
        )

        amt = max(0.0, float(request.order_amount))
        log_amt = math.log1p(amt)
        pm = request.payment_method.upper()
        cat = request.product_category.lower()
        tier = str(request.delivery_pincode_tier)
        tod = request.time_of_day.lower()

        is_cod = 1.0 if pm == "COD" else 0.0
        is_upi = 1.0 if pm == "UPI" else 0.0
        is_card = 1.0 if pm in ("CREDIT_CARD", "DEBIT_CARD") else 0.0
        is_high_risk_cat = 1.0 if cat in HIGH_RISK_CATEGORIES else 0.0
        is_tier3 = 1.0 if "3" in tier else 0.0
        is_tier2 = 1.0 if "2" in tier else 0.0
        is_night = 1.0 if tod == "night" else 0.0
        ret_rate = float(request.customer_return_rate)
        disp = float(request.customer_dispute_count)
        acct_age = float(request.customer_account_age_days)

        return {
            "order_amount": amt,
            "log_order_amount": log_amt,
            "is_cod": is_cod,
            "is_upi": is_upi,
            "is_card": is_card,
            "is_high_risk_category": is_high_risk_cat,
            "is_tier3": is_tier3,
            "is_tier2": is_tier2,
            "is_night_order": is_night,
            "customer_return_rate": ret_rate,
            "customer_dispute_count": disp,
            "customer_account_age_days": acct_age,
            "discount_percentage": float(request.discount_percentage),
            "basket_has_multiple_high_value": 1.0 if request.basket_has_multiple_high_value else 0.0,
            "tx_count_1h": tx_1h,
            "tx_count_24h": tx_24h,
            "amt_sum_24h": float(causal_dict["amt_sum_24h"]),
            "amt_ratio_to_user_avg": float(causal_dict["amt_ratio_to_user_avg"]),
            "amt_zscore": float(causal_dict["amt_zscore"]),
            "time_since_last_tx_sec": float(causal_dict["time_since_last_tx_sec"]),
            "prior_customer_tx_count": float(causal_dict["prior_customer_tx_count"]),
            "is_first_seen_customer": first_seen,
            "device_distinct_users_all": float(causal_dict["device_distinct_users_all"]),
            "ip_distinct_users_all": float(causal_dict["ip_distinct_users_all"]),
            "cod_x_high_risk_cat": is_cod * is_high_risk_cat,
            "cod_x_log_amt": is_cod * log_amt,
            "new_acct_x_log_amt": (1.0 if acct_age < 21.0 else 0.0) * log_amt,
            "return_rate_x_disputes": ret_rate * (1.0 + disp),
        }

    async def score_transaction(self, request: RiskScoreRequest) -> RiskScoreResponse:
        """Score a transaction through Stage 1 (Causal ML) and optionally Stage 2 (LLM Gray Zone)."""
        start_time = time.perf_counter()

        # Extract strictly causal point-in-time velocity + ring signals before committing this tx
        domain = request.email_domain
        causal = self.feature_store.extract_and_commit(
            customer_id=request.customer_id or request.transaction_id,
            amount=request.order_amount,
            timestamp_sec=request.timestamp_sec,
            device_fingerprint=request.device_fingerprint,
            ip_address=request.customer_ip,
            email_domain=domain,
            commit=request.commit_to_feature_store,
        )
        causal_dict = causal.to_dict()

        # ─── Stage 1: Fast Calibrated ML Inference (< 2 ms) ──────────────────
        if self.bundle is not None:
            feat_dict = self._build_aligned_feature_dict(request, causal_dict)
            calib_prob, score, shap_factors = self.bundle.predict_with_explanations(feat_dict)
            reasons = format_shap_reasons(shap_factors)
            model_used = self.bundle.model_version
            cascade_stage = "stage1_ml"
        else:
            score = self._fallback_score(request, causal_dict)
            calib_prob = round(score / 100.0, 4)
            reasons = self._fallback_reasons(request, causal_dict)
            model_used = "heuristic-fallback"
            cascade_stage = "stage1_heuristic"

        risk_band = self._determine_risk_band(score)
        action = RISK_ACTIONS.get(risk_band.value, "Manual review recommended.")
        llm_invoked = False

        # ─── Stage 2: Gray-Zone LLM Enrichment (Bounded & Circuit-Protected) ─
        if request.enable_llm_review and (CASCADE_GRAY_ZONE_LOW <= calib_prob <= CASCADE_GRAY_ZONE_HIGH):
            llm_invoked = True
            prompt = self._build_prompt(request, causal_dict, score)
            llm_res = await self.llm_gateway.generate(
                model=self.model_name,
                system_prompt=RISK_SCORER_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.1,
                max_tokens=320,
                timeout_sec=RISK_SCORE_TIMEOUT_SEC,
            )
            if llm_res.ok:
                parsed = self._parse_response(llm_res.text)
                if "score" in parsed:
                    try:
                        llm_score = max(0, min(100, int(parsed["score"])))
                        # Guardrail: Stage 1 ML anchors 80% of score so prompt injection cannot invert verdict
                        score = max(0, min(100, int(round(0.80 * score + 0.20 * llm_score))))
                        calib_prob = round(score / 100.0, 4)
                        risk_band = self._determine_risk_band(score)
                    except (TypeError, ValueError):
                        pass
                llm_reasons = parsed.get("reasons")
                if isinstance(llm_reasons, list) and llm_reasons:
                    reasons = [str(r) for r in llm_reasons[:3]]
                if parsed.get("recommended_action"):
                    action = str(parsed["recommended_action"])
                model_used = f"{model_used} + {self.model_name}"
                cascade_stage = "stage2_llm_grayzone"
            else:
                cascade_stage = f"stage1_ml (llm_{llm_res.circuit_state.lower()})"

        inference_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        fp_cost = f"₹{round(AVG_ORDER_VALUE * max(0.05, 1.0 - calib_prob), 0):.0f} (expected margin at risk if false positive)"

        return RiskScoreResponse(
            transaction_id=request.transaction_id,
            risk_score=score,
            calibrated_probability=round(calib_prob, 4),
            risk_band=risk_band,
            top_reasons=reasons[:3] if reasons else ["No elevated risk signals detected"],
            recommended_action=action,
            false_positive_cost=fp_cost,
            inference_time_ms=inference_time_ms,
            model_used=model_used,
            cascade_stage=cascade_stage,
            llm_invoked=llm_invoked,
            causal_signals={
                "tx_count_1h": causal_dict["tx_count_1h"],
                "tx_count_24h": causal_dict["tx_count_24h"],
                "amt_ratio_to_user_avg": causal_dict["amt_ratio_to_user_avg"],
                "device_distinct_users_all": causal_dict["device_distinct_users_all"],
                "ip_distinct_users_all": causal_dict["ip_distinct_users_all"],
            },
            scored_at=datetime.now(timezone.utc).isoformat(),
        )

    def _build_prompt(self, request: RiskScoreRequest, causal: dict, ml_score: int) -> str:
        payload = {
            **request.model_dump(exclude={"enable_llm_review", "commit_to_feature_store"}),
            "stage1_ml_score": ml_score,
            "causal_tx_1h": causal["tx_count_1h"],
            "causal_tx_24h": causal["tx_count_24h"],
            "causal_amt_ratio": causal["amt_ratio_to_user_avg"],
            "causal_device_users": causal["device_distinct_users_all"],
            "causal_ip_users": causal["ip_distinct_users_all"],
        }
        details = json.dumps(payload, indent=2, default=str)
        return RISK_SCORER_USER_PROMPT.format(transaction_details=details)

    def _parse_response(self, raw: str) -> dict:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        match = re.search(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        return {}

    def _determine_risk_band(self, score: int) -> RiskBand:
        for band_name, (low, high) in RISK_THRESHOLDS.items():
            if low <= score <= high:
                return RiskBand(band_name)
        crit_low = RISK_THRESHOLDS.get("CRITICAL", (78, 100))[0]
        return RiskBand.CRITICAL if score >= crit_low else RiskBand.LOW

    def _fallback_score(self, request: RiskScoreRequest, causal: dict) -> int:
        """Fallback scoring used only when serialized ML bundle is absent."""
        score = 8
        if request.customer_return_rate > 0.35:
            score += 28
        if request.customer_dispute_count >= 2:
            score += 20
        if request.customer_account_age_days < 18 and request.order_amount > 4000:
            score += 20
        if request.payment_method.upper() == "COD" and request.product_category in HIGH_RISK_CATEGORIES:
            score += 22
        if causal.get("tx_count_1h", 0) >= 2:
            score += 20
        if causal.get("device_distinct_users_all", 0) >= 2:
            score += 25
        if causal.get("amt_ratio_to_user_avg", 1.0) > 3.0:
            score += 12
        return min(100, max(0, score))

    def _fallback_reasons(self, request: RiskScoreRequest, causal: dict) -> list[str]:
        reasons = []
        if causal.get("device_distinct_users_all", 0) >= 2:
            reasons.append(f"Device shared across {causal['device_distinct_users_all']} distinct accounts")
        if causal.get("tx_count_1h", 0) >= 2:
            reasons.append(f"Rapid velocity burst ({causal['tx_count_1h']} orders in last 1h)")
        if request.customer_return_rate > 0.35:
            reasons.append(f"Elevated customer return rate ({request.customer_return_rate:.0%})")
        if request.payment_method.upper() == "COD" and request.product_category in HIGH_RISK_CATEGORIES:
            reasons.append(f"COD payment on high-risk category ({request.product_category})")
        if request.customer_dispute_count >= 2:
            reasons.append(f"Prior dispute history ({request.customer_dispute_count} disputes)")
        if not reasons:
            reasons.append(f"Baseline order risk (₹{request.order_amount:,.0f})")
        return reasons[:3]

    async def score_batch(self, requests: list[RiskScoreRequest]) -> list[RiskScoreResponse]:
        results = []
        for req in requests:
            results.append(await self.score_transaction(req))
        return results
