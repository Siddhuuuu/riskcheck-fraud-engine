"""
RiskCheck — Return Risk Scorer
Uses phi4-mini via Ollama to score transactions for return/refund fraud risk.
Falls back to rule-based heuristics if LLM is unavailable.
"""
import json
import re
import time
import logging
import httpx
from datetime import datetime, timezone

from app.models.schemas import RiskScoreRequest, RiskScoreResponse, RiskBand
from app.config import (
    OLLAMA_BASE_URL, RISK_SCORER_MODEL, RISK_THRESHOLDS, RISK_ACTIONS,
    AVG_ORDER_VALUE, RISK_SCORE_TIMEOUT_SEC, HIGH_RISK_CATEGORIES
)
from app.core.prompts import RISK_SCORER_SYSTEM_PROMPT, RISK_SCORER_USER_PROMPT

logger = logging.getLogger(__name__)


class RiskScorer:
    """Scores transactions for return/refund fraud risk using phi4-mini."""

    _last_check_time = 0.0
    _is_ollama_available = None

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or RISK_SCORER_MODEL
        self.ollama_url = f"{OLLAMA_BASE_URL}/api/generate"

    def is_service_available(self) -> bool:
        """Check if Ollama service is reachable with 5-second caching."""
        now = time.time()
        if RiskScorer._is_ollama_available is not None and (now - RiskScorer._last_check_time) < 5.0:
            return RiskScorer._is_ollama_available

        try:
            import socket
            from urllib.parse import urlparse
            parsed = urlparse(self.ollama_url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 11434
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.15)
            res = s.connect_ex((host, port))
            s.close()
            RiskScorer._is_ollama_available = (res == 0)
        except Exception:
            RiskScorer._is_ollama_available = False

        RiskScorer._last_check_time = now
        return RiskScorer._is_ollama_available

    async def score_transaction(self, request: RiskScoreRequest) -> RiskScoreResponse:
        """Score a single transaction. Tries LLM first, falls back to heuristics."""
        start_time = time.time()

        score = 0
        risk_band = RiskBand.LOW
        reasons = []
        action = ""
        used_fallback = False

        if not self.is_service_available():
            score = self._fallback_score(request)
            risk_band = self._determine_risk_band(score)
            reasons = self._fallback_reasons(request, score)
            action = RISK_ACTIONS.get(risk_band.value, "Manual review recommended.")
            used_fallback = True
        else:
            prompt = self._build_prompt(request)
            payload = {
                "model": self.model_name,
                "system": RISK_SCORER_SYSTEM_PROMPT,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 512},
            }

            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        self.ollama_url, json=payload,
                        timeout=RISK_SCORE_TIMEOUT_SEC
                    )
                    resp.raise_for_status()
                    raw_response = resp.json().get("response", "")
                    parsed = self._parse_response(raw_response)

                    score = int(parsed.get("score", 0))
                    score = max(0, min(100, score))
                    risk_band = self._determine_risk_band(score)
                    reasons = parsed.get("reasons", [])
                    if isinstance(reasons, str):
                        reasons = [reasons]
                    action = parsed.get("recommended_action", RISK_ACTIONS.get(risk_band.value, ""))

            except Exception as e:
                logger.warning(f"LLM scoring failed, using fallback: {e}")
                score = self._fallback_score(request)
                risk_band = self._determine_risk_band(score)
                reasons = self._fallback_reasons(request, score)
                action = RISK_ACTIONS.get(risk_band.value, "Manual review recommended.")
                used_fallback = True

        inference_time_ms = round((time.time() - start_time) * 1000, 1)

        # Compute false positive cost
        fp_cost = f"₹{round(AVG_ORDER_VALUE * (score / 100), 0):.0f} (estimated lost sale if wrong)"

        if not action:
            action = RISK_ACTIONS.get(risk_band.value, "")

        return RiskScoreResponse(
            transaction_id=request.transaction_id,
            risk_score=score,
            risk_band=risk_band,
            top_reasons=reasons[:3] if reasons else ["No specific risk factors identified"],
            recommended_action=action,
            false_positive_cost=fp_cost,
            inference_time_ms=inference_time_ms,
            model_used=self.model_name if not used_fallback else f"{self.model_name} (fallback-heuristic)",
            scored_at=datetime.now(timezone.utc).isoformat(),
        )

    def _build_prompt(self, request: RiskScoreRequest) -> str:
        """Build the user prompt from template and request data."""
        details = json.dumps(request.model_dump(), indent=2, default=str)
        return RISK_SCORER_USER_PROMPT.format(transaction_details=details)

    def _parse_response(self, raw: str) -> dict:
        """Robust JSON parsing with multiple fallback strategies."""
        # Strategy 1: Direct JSON parse
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # Strategy 2: Extract from markdown code block
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Strategy 3: Find any JSON object
        match = re.search(r'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        logger.warning(f"Failed to parse LLM response: {raw[:200]}")
        return {}

    def _determine_risk_band(self, score: int) -> RiskBand:
        """Map score to risk band using configured thresholds."""
        for band_name, (low, high) in RISK_THRESHOLDS.items():
            if low <= score <= high:
                return RiskBand(band_name)
        return RiskBand.CRITICAL if score > 85 else RiskBand.LOW

    def _fallback_score(self, request: RiskScoreRequest) -> int:
        """Rule-based heuristic scoring when LLM is unavailable."""
        score = 5

        # Customer history risk (strongest signal)
        if request.customer_return_rate > 0.35:
            score += 30
        elif request.customer_return_rate > 0.20:
            score += 8

        # Account age + high value order
        if request.customer_account_age_days < 18 and request.order_amount > 4000:
            score += 25
        elif request.customer_account_age_days < 30:
            score += 5

        # Payment method & category combinations
        is_cod = request.payment_method.upper() == "COD"
        if is_cod and request.product_category in HIGH_RISK_CATEGORIES:
            score += 25
        elif is_cod and request.order_amount > 10000:
            score += 20
        elif is_cod:
            score += 5

        # Dispute history
        if request.customer_dispute_count >= 3:
            score += 25
        elif request.customer_dispute_count >= 1:
            score += 8

        # Heavy discount on high-value item
        if request.discount_percentage > 38 and request.order_amount > 4000:
            score += 20

        # First order high-value from Tier3
        is_tier3 = "3" in str(request.delivery_pincode_tier)
        if request.first_order and request.order_amount > 6000 and is_tier3:
            score += 25

        # High velocity
        if request.orders_last_30_days > 5:
            score += 20

        # Multiple high-value items
        if request.basket_has_multiple_high_value:
            score += 10

        return min(100, max(0, score))

    def _fallback_reasons(self, request: RiskScoreRequest, score: int) -> list[str]:
        """Generate human-readable reasons from the rule-based scoring."""
        reasons = []

        if request.payment_method.upper() == "COD":
            reasons.append(f"COD payment method carries higher fraud risk")

        if request.customer_return_rate > 0.4:
            reasons.append(f"Customer has high return rate ({request.customer_return_rate:.0%})")

        if request.customer_dispute_count > 0:
            reasons.append(f"Customer has {request.customer_dispute_count} prior disputes")

        if request.customer_account_age_days < 14:
            reasons.append(f"New account (only {request.customer_account_age_days} days old)")

        if request.order_amount > 10000:
            reasons.append(f"High order value (₹{request.order_amount:,.0f})")

        if request.first_order and request.order_amount > 8000:
            reasons.append(f"First order with high value (₹{request.order_amount:,.0f})")

        if request.orders_last_30_days > 5:
            reasons.append(f"High velocity: {request.orders_last_30_days} orders in 30 days")

        if request.discount_percentage > 40:
            reasons.append(f"Heavy discount ({request.discount_percentage:.0f}%) may indicate promo abuse")

        if request.product_category in HIGH_RISK_CATEGORIES:
            reasons.append(f"High-risk category: {request.product_category}")

        if not reasons:
            reasons.append("No significant risk factors detected (heuristic scoring)")

        return reasons[:3]

    async def score_batch(self, requests: list[RiskScoreRequest]) -> list[RiskScoreResponse]:
        """Score a batch of transactions sequentially."""
        results = []
        for req in requests:
            result = await self.score_transaction(req)
            results.append(result)
        return results
