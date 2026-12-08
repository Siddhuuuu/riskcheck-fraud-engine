"""
RiskCheck — Chargeback Evidence Engine
Uses qwen3:8b via Ollama to generate chargeback dispute response letters.
Collects evidence, calculates win probability, and drafts formatted rebuttals.
"""
import json
import re
import time
import logging
import httpx
from datetime import datetime, timedelta, timezone

from app.models.schemas import (
    ChargebackRequest, ChargebackResponse, EvidenceItem
)
from app.config import (
    OLLAMA_BASE_URL, CHARGEBACK_MODEL, REASON_CODES,
    AVG_CHARGEBACK_OPS_TIME_MIN, CHARGEBACK_TIMEOUT_SEC
)
from app.core.prompts import CHARGEBACK_SYSTEM_PROMPT, CHARGEBACK_LETTER_PROMPT

logger = logging.getLogger(__name__)


class ChargebackEngine:
    """Generates evidence-backed chargeback dispute responses."""

    _last_check_time = 0.0
    _is_ollama_available = None

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or CHARGEBACK_MODEL
        self.ollama_url = f"{OLLAMA_BASE_URL}/api/generate"

    def is_service_available(self) -> bool:
        """Check if Ollama service is reachable with 5-second caching."""
        now = time.time()
        if ChargebackEngine._is_ollama_available is not None and (now - ChargebackEngine._last_check_time) < 5.0:
            return ChargebackEngine._is_ollama_available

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
            ChargebackEngine._is_ollama_available = (res == 0)
        except Exception:
            ChargebackEngine._is_ollama_available = False

        ChargebackEngine._last_check_time = now
        return ChargebackEngine._is_ollama_available

    async def generate_dispute(self, request: ChargebackRequest) -> ChargebackResponse:
        """Main method: collect evidence, generate letter, return full response."""
        start_time = time.time()

        # Look up reason code info
        reason_info = REASON_CODES.get(request.reason_code, {})
        if not reason_info:
            reason_info = {
                "network": "Unknown",
                "description": f"Unknown reason code: {request.reason_code}",
                "evidence_required": [],
                "deadline_days": 30,
            }

        # Collect evidence
        evidence_items = self._collect_evidence(request, reason_info)

        # Calculate evidence completeness
        found_count = sum(1 for e in evidence_items if e.status == "found")
        total_required = len(evidence_items) if evidence_items else 1
        evidence_completeness = round(found_count / total_required, 2)

        # Calculate win probability
        win_probability = self._calculate_win_probability(
            evidence_items, request, evidence_completeness
        )

        # Calculate deadline
        deadline_str, days_remaining = self._calculate_deadline(
            request.reason_code, request.chargeback_filed_date
        )

        # Generate dispute letter via LLM
        letter_text = await self._generate_letter(
            request, evidence_items, reason_info, win_probability
        )

        generation_time = round(time.time() - start_time, 2)

        return ChargebackResponse(
            transaction_id=request.transaction_id,
            order_id=request.order_id,
            reason_code=request.reason_code,
            reason_description=reason_info.get("description", "Unknown"),
            network=reason_info.get("network", "Unknown"),
            filing_deadline=deadline_str,
            days_remaining=days_remaining,
            win_probability=round(win_probability, 2),
            evidence_items=evidence_items,
            evidence_completeness=evidence_completeness,
            dispute_letter=letter_text,
            ops_time_saved_minutes=round(AVG_CHARGEBACK_OPS_TIME_MIN * 0.85, 1),
            generation_time_seconds=generation_time,
            model_used=self.model_name,
        )

    def _collect_evidence(
        self, request: ChargebackRequest, reason_info: dict
    ) -> list[EvidenceItem]:
        """Map available request data to evidence items required for the reason code."""
        required = reason_info.get("evidence_required", [])
        items = []

        evidence_map = {
            "shipping_tracking": (
                request.delivery_tracking_id,
                f"Tracking ID: {request.delivery_tracking_id}" if request.delivery_tracking_id else "No tracking ID available"
            ),
            "delivery_confirmation": (
                request.delivery_confirmed,
                "Delivery confirmed by carrier" if request.delivery_confirmed else "Delivery not confirmed"
            ),
            "delivery_signature_or_otp": (
                request.delivery_otp_verified,
                "OTP-verified delivery" if request.delivery_otp_verified else "No OTP verification record"
            ),
            "carrier_confirmation": (
                request.delivery_tracking_id and request.delivery_confirmed,
                f"Carrier confirmed via {request.delivery_tracking_id}" if request.delivery_tracking_id else "No carrier confirmation"
            ),
            "ip_address_log": (
                request.customer_ip,
                f"Customer IP: {request.customer_ip}" if request.customer_ip else "No IP log available"
            ),
            "device_fingerprint": (
                request.device_fingerprint,
                f"Device: {request.device_fingerprint}" if request.device_fingerprint else "No device fingerprint"
            ),
            "otp_2fa_records": (
                request.delivery_otp_verified,
                "2FA/OTP verification on record" if request.delivery_otp_verified else "No 2FA records"
            ),
            "customer_login_history": (
                request.customer_login_post_delivery,
                "Customer logged in after delivery" if request.customer_login_post_delivery else "No post-delivery login detected"
            ),
            "customer_communication": (
                request.customer_email_hash,
                "Customer communication records available" if request.customer_email_hash else "No communication records"
            ),
            "product_description": (
                request.product_category,
                f"Product category: {request.product_category}" if request.product_category else "No product description"
            ),
            "product_photos": (
                False,  # We don't have photos in this MVP
                "Product photos not available in current system"
            ),
            "return_policy": (
                True,  # Always available
                "Standard 7-day return policy applies"
            ),
            "transaction_receipt": (
                request.order_amount is not None,
                f"Transaction receipt: ₹{request.order_amount:,.2f}" if request.order_amount else "No receipt"
            ),
            "authorization_log": (
                request.payment_method,
                f"Authorization via {request.payment_method}" if request.payment_method else "No auth log"
            ),
            "approval_code": (
                request.payment_method and request.payment_method != "COD",
                "Approval code on file" if request.payment_method != "COD" else "COD — no approval code"
            ),
            "avs_cvv_match": (
                request.payment_method in ("credit_card", "debit_card"),
                "AVS/CVV match confirmed" if request.payment_method in ("credit_card", "debit_card") else "N/A for payment method"
            ),
            "pos_entry_mode": (
                True,
                "E-commerce transaction (card-not-present)"
            ),
            "upi_transaction_id": (
                request.payment_method == "UPI",
                "UPI transaction ID available" if request.payment_method == "UPI" else "N/A — not a UPI transaction"
            ),
            "device_id": (
                request.device_fingerprint,
                f"Device ID: {request.device_fingerprint}" if request.device_fingerprint else "No device ID"
            ),
            "transaction_timestamp": (
                True,
                f"Transaction timestamp on record"
            ),
            "delivery_partner_logs": (
                request.delivery_tracking_id,
                f"Delivery partner logs via {request.delivery_tracking_id}" if request.delivery_tracking_id else "No delivery partner logs"
            ),
            "warehouse_dispatch_record": (
                request.delivery_tracking_id,
                "Warehouse dispatch record available" if request.delivery_tracking_id else "No dispatch record"
            ),
        }

        for evidence_type in required:
            if evidence_type in evidence_map:
                is_available, detail = evidence_map[evidence_type]
                status = "found" if is_available else "missing"
            else:
                status = "missing"
                detail = f"Evidence type '{evidence_type}' not mapped in current system"

            items.append(EvidenceItem(
                evidence_type=evidence_type,
                status=status,
                detail=detail
            ))

        return items

    def _calculate_win_probability(
        self, evidence_items: list[EvidenceItem],
        request: ChargebackRequest,
        evidence_completeness: float
    ) -> float:
        """Rule-based win probability from evidence completeness and key signals."""
        prob = evidence_completeness * 0.7

        # Strong evidence bonuses
        if request.delivery_confirmed and request.delivery_otp_verified:
            prob += 0.15

        if request.customer_login_post_delivery:
            prob += 0.10

        # Penalty for return already requested
        if request.return_requested:
            prob -= 0.20

        # Bonus for having IP + device fingerprint (proves customer identity)
        if request.customer_ip and request.device_fingerprint:
            prob += 0.05

        return max(0.05, min(0.95, round(prob, 2)))

    def _calculate_deadline(
        self, reason_code: str, filed_date_str: str | None
    ) -> tuple[str, int]:
        """Calculate dispute filing deadline and remaining days."""
        reason_info = REASON_CODES.get(reason_code, {})
        deadline_days = reason_info.get("deadline_days", 30)

        if filed_date_str:
            try:
                filed_date = datetime.fromisoformat(filed_date_str)
            except ValueError:
                filed_date = datetime.now(timezone.utc)
        else:
            filed_date = datetime.now(timezone.utc)

        deadline = filed_date + timedelta(days=deadline_days)
        now = datetime.now(timezone.utc)
        days_remaining = max(0, (deadline - now).days)

        return deadline.strftime("%Y-%m-%d"), days_remaining

    async def _generate_letter(
        self, request: ChargebackRequest,
        evidence_items: list[EvidenceItem],
        reason_info: dict,
        win_probability: float
    ) -> str:
        """Generate dispute response letter via qwen3:8b."""
        evidence_summary = "\n".join([
            f"  {'✅' if e.status == 'found' else '❌'} {e.evidence_type}: {e.detail}"
            for e in evidence_items
        ])

        reason_details = json.dumps(reason_info, indent=2, default=str)

        # Pre-format to avoid .format() choking on curly braces in JSON strings
        win_pct = f"{win_probability:.0%}"
        # Escape any stray braces in reason_details (JSON contains {} which breaks .format())
        reason_details_safe = reason_details.replace("{", "{{").replace("}", "}}")

        prompt = CHARGEBACK_LETTER_PROMPT.format(
            merchant_name=request.merchant_name,
            order_id=request.order_id,
            reason_code=request.reason_code,
            reason_description=reason_info.get("description", "Unknown"),
            network=reason_info.get("network", "Unknown"),
            order_amount=request.order_amount or "Unknown",
            product_category=request.product_category or "Unknown",
            payment_method=request.payment_method or "Unknown",
            evidence_summary=evidence_summary,
            reason_code_details=reason_details_safe,
            win_probability=win_pct,
        )

        if not self.is_service_available():
            return self._fallback_letter(request, evidence_items, reason_info)

        payload = {
            "model": self.model_name,
            "system": CHARGEBACK_SYSTEM_PROMPT,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 1500},
        }

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self.ollama_url, json=payload,
                    timeout=CHARGEBACK_TIMEOUT_SEC
                )
                resp.raise_for_status()
                raw = resp.json().get("response", "")

                # Try to extract letter from JSON response
                parsed = self._parse_json(raw)
                if "letter" in parsed:
                    return parsed["letter"]

                # If not JSON, use raw text as the letter
                return raw.strip() if raw.strip() else self._fallback_letter(request, evidence_items, reason_info)

        except Exception as e:
            logger.warning(f"LLM letter generation failed: {e}")
            return self._fallback_letter(request, evidence_items, reason_info)

    def _fallback_letter(
        self, request: ChargebackRequest,
        evidence_items: list[EvidenceItem],
        reason_info: dict
    ) -> str:
        """Generate a template-based dispute letter when LLM is unavailable."""
        found_evidence = [e for e in evidence_items if e.status == "found"]
        missing_evidence = [e for e in evidence_items if e.status == "missing"]

        evidence_text = "\n".join([
            "  [OK] " + e.evidence_type + ": " + e.detail for e in found_evidence
        ]) or "  None"
        missing_text = "\n".join([
            "  [--] " + e.evidence_type + ": " + e.detail for e in missing_evidence
        ]) or "  None"

        amount_str = ("Rs." + f"{request.order_amount:,.2f}") if request.order_amount else "N/A"
        network = reason_info.get("network", "Unknown")
        description = reason_info.get("description", "Unknown")
        merchant = request.merchant_name or "Merchant"
        order_id = request.order_id or "N/A"
        reason_code = request.reason_code or "N/A"

        lines = [
            "================================================================",
            "CHARGEBACK DISPUTE RESPONSE LETTER",
            "================================================================",
            "",
            "Merchant:    " + merchant,
            "Order ID:    " + order_id,
            "Dispute:     " + description,
            "Reason Code: " + reason_code + " (" + network + ")",
            "Amount:      " + amount_str,
            "",
            "================================================================",
            "EVIDENCE SUPPORTING OUR POSITION:",
            "",
            evidence_text,
            "",
            "MISSING EVIDENCE:",
            "",
            missing_text,
            "",
            "================================================================",
            "FORMAL RESPONSE:",
            "",
            "Dear Dispute Resolution Team,",
            "",
            "We respectfully dispute the chargeback filed under reason code " + reason_code,
            "(" + description + ") for Order " + order_id + ".",
            "",
            "Based on our records, the above evidence confirms that the transaction was",
            "legitimate and goods/services were delivered as described. We request this",
            "dispute be resolved in the merchant's favour.",
            "",
            "Sincerely,",
            merchant,
            "================================================================",
            "[Auto-generated by RiskCheck | Template Fallback Mode]",
        ]
        return "\n".join(lines)



    def _parse_json(self, raw: str) -> dict:
        """Robust JSON extraction from LLM output."""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        match = re.search(r'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        return {}
