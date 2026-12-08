"""
RiskCheck — Chargeback Evidence & Grounded Rebuttal Engine
Uses LLMGateway (with 3-state Circuit Breaker) + post-generation zero-fabrication verification.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.config import (
    AVG_CHARGEBACK_OPS_TIME_MIN,
    CHARGEBACK_MODEL,
    CHARGEBACK_TIMEOUT_SEC,
    REASON_CODES,
)
from app.core.llm_client import LLMGateway
from app.core.prompts import CHARGEBACK_LETTER_PROMPT, CHARGEBACK_SYSTEM_PROMPT
from app.models.schemas import ChargebackRequest, ChargebackResponse, EvidenceItem

logger = logging.getLogger(__name__)


_DASH_AND_SPACE_TRANSLATION = str.maketrans({
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen (commonly emitted by reasoning LLMs)
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2015": "-",  # horizontal bar
    "\u2212": "-",  # minus sign
    "\u00a0": " ",  # non-breaking space
    "\u2009": " ",  # thin space
    "\u202f": " ",  # narrow no-break space
})

_CARRIER_BRAND_PATTERNS = (
    "delhivery",
    "bluedart",
    "blue dart",
    "dtdc",
    "fedex",
    "dhl",
    "ecom express",
    "xpressbees",
    "ekart",
    "shadowfax",
    "india post",
)


def _normalize_for_audit(text: str) -> str:
    """Normalize typographic dashes/spaces before deterministic substring checks."""
    return text.translate(_DASH_AND_SPACE_TRANSLATION).lower()


def verify_letter_groundedness(
    letter: str,
    evidence_items: list[EvidenceItem],
    request: ChargebackRequest,
) -> tuple[bool, list[str], float]:
    """
    Deterministic zero-fabrication audit on generated chargeback letters.
    Checks that:
      1. Missing OTP/tracking/delivery/IP/communication evidence is NEVER fabricated.
      2. Unverified courier brand names, synthetic phone/email PII, or fake seals are blocked.
      3. Prompt-provided evidence identifiers (normalized for Unicode dashes) are actually cited.
    Returns: (passed, violation_list, citation_ratio)
    """
    low = _normalize_for_audit(letter)
    violations: list[str] = []

    # Remove the explicit "MISSING EVIDENCE" section before scanning for positive false claims
    affirmative_body = re.split(r"missing\s+evidence\s*:", low, maxsplit=1)[0]

    # 1. Zero-fabrication checks
    if not request.delivery_otp_verified:
        otp_false_claims = [
            "otp-verified", "otp verified", "verified via otp",
            "verified by otp", "2fa verified", "confirmed via otp", "otp authentication succeeded",
        ]
        if any(pat in affirmative_body for pat in otp_false_claims):
            violations.append("Hallucinated OTP/2FA verification when delivery_otp_verified=False")

    if not request.delivery_confirmed:
        if any(p in affirmative_body for p in ["delivery confirmed by carrier", "confirmed delivery on", "carrier confirmed delivery"]):
            violations.append("Hallucinated carrier delivery confirmation when delivery_confirmed=False")

    if not request.delivery_tracking_id:
        if re.search(r"tracking\s*(id|number|#)?\s*[:#]?\s*[a-z]{2,5}-\d{5,}", affirmative_body):
            violations.append("Fabricated shipping tracking identifier when delivery_tracking_id is missing")

    if not request.customer_ip:
        if re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", affirmative_body):
            violations.append("Fabricated customer IPv4 address when customer_ip is missing")

    if request.return_requested is True:
        if "no return was requested" in affirmative_body or "customer never requested a return" in affirmative_body:
            violations.append("Contradicted request.return_requested=True")

    # 2. Anti-boilerplate PII / carrier / missing-evidence fabrication checks
    if re.search(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", low):
        violations.append("Fabricated email address not present in ChargebackRequest schema")

    if re.search(r"(?:\+\d{1,3}[\s-]\d{2,5}[\s-]\d{3,}|\b(?:phone|tel|telephone)\s*[:#]\s*[\d\s+()-]{7,})", low):
        violations.append("Fabricated phone number not present in ChargebackRequest schema")

    allowed_payload_text = _normalize_for_audit(
        " ".join(
            part for part in (
                request.merchant_name,
                request.delivery_tracking_id,
                *(e.detail for e in evidence_items if e.status == "found"),
            ) if part
        )
    )
    for carrier in _CARRIER_BRAND_PATTERNS:
        if re.search(rf"\b{re.escape(carrier)}\b", low) and carrier not in allowed_payload_text:
            violations.append(f"Unverified carrier name '{carrier}' not provided in request payload")

    missing_comm = any(
        e.evidence_type == "customer_communication" and e.status == "missing"
        for e in evidence_items
    )
    if missing_comm:
        outreach_fabrications = [
            "attempted to contact",
            "reached out to the cardholder",
            "reached out to the customer",
            "satisfaction check",
            "follow-up call",
            "followed up with the customer",
        ]
        if any(pat in low for pat in outreach_fabrications):
            violations.append("Fabricated customer outreach claim when customer_communication is missing")

    if any(pat in low for pat in ["official seal", "bearing the carrier's seal"]):
        violations.append("Fabricated document seal claim not supported by payload")

    # 3. Positive citation coverage aligned strictly with identifiers present in the prompt
    evidence_blob = _normalize_for_audit(
        " ".join(e.detail for e in evidence_items if e.status == "found")
    )
    required_anchors = []
    if request.order_id:
        required_anchors.append(_normalize_for_audit(request.order_id))
    if request.reason_code:
        required_anchors.append(_normalize_for_audit(request.reason_code))
    if request.delivery_tracking_id:
        norm_trk = _normalize_for_audit(request.delivery_tracking_id)
        if norm_trk in evidence_blob:
            required_anchors.append(norm_trk)
    if request.customer_ip:
        norm_ip = _normalize_for_audit(request.customer_ip)
        if norm_ip in evidence_blob:
            required_anchors.append(norm_ip)

    if required_anchors:
        cited = sum(1 for a in required_anchors if a in low)
        citation_ratio = round(cited / len(required_anchors), 3)
    else:
        citation_ratio = 1.0

    return (len(violations) == 0), violations, citation_ratio


class ChargebackEngine:
    """Generates evidence-backed, grounded chargeback dispute responses."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        llm_gateway: Optional[LLMGateway] = None,
    ) -> None:
        self.model_name = model_name or CHARGEBACK_MODEL
        self.llm_gateway = llm_gateway or LLMGateway()

    async def generate_dispute(self, request: ChargebackRequest) -> ChargebackResponse:
        """Collect evidence, score completeness & win probability, draft & verify grounded letter."""
        start_time = time.perf_counter()

        reason_info = REASON_CODES.get(request.reason_code, {})
        if not reason_info:
            reason_info = {
                "network": "Unknown",
                "description": f"Unknown reason code: {request.reason_code}",
                "evidence_required": [],
                "deadline_days": 30,
            }

        evidence_items = self._collect_evidence(request, reason_info)
        found_count = sum(1 for e in evidence_items if e.status == "found")
        total_required = len(evidence_items) if evidence_items else 1
        evidence_completeness = round(found_count / total_required, 2)

        win_probability = self._calculate_win_probability(
            evidence_items, request, evidence_completeness
        )
        deadline_str, days_remaining = self._calculate_deadline(
            request.reason_code, request.chargeback_filed_date
        )

        letter_text, model_used, grounded, violations, citation_ratio, circuit_state = (
            await self._generate_letter(request, evidence_items, reason_info, win_probability)
        )

        generation_time = round(time.perf_counter() - start_time, 3)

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
            model_used=model_used,
            groundedness_passed=grounded,
            hallucination_flags=violations,
            evidence_citation_rate=citation_ratio,
            circuit_state=circuit_state,
        )

    def _collect_evidence(self, request: ChargebackRequest, reason_info: dict) -> list[EvidenceItem]:
        required = reason_info.get("evidence_required", [])
        evidence_map = {
            "shipping_tracking": (
                request.delivery_tracking_id,
                f"Tracking ID: {request.delivery_tracking_id}" if request.delivery_tracking_id else "No tracking ID available",
            ),
            "delivery_confirmation": (
                request.delivery_confirmed,
                "Delivery confirmed by carrier" if request.delivery_confirmed else "Delivery not confirmed",
            ),
            "delivery_signature_or_otp": (
                request.delivery_otp_verified,
                "OTP-verified delivery" if request.delivery_otp_verified else "No OTP verification record",
            ),
            "carrier_confirmation": (
                bool(request.delivery_tracking_id and request.delivery_confirmed),
                f"Carrier confirmed via {request.delivery_tracking_id}" if (request.delivery_tracking_id and request.delivery_confirmed) else "No carrier confirmation",
            ),
            "ip_address_log": (
                request.customer_ip,
                f"Customer IP: {request.customer_ip}" if request.customer_ip else "No IP log available",
            ),
            "device_fingerprint": (
                request.device_fingerprint,
                f"Device: {request.device_fingerprint}" if request.device_fingerprint else "No device fingerprint",
            ),
            "otp_2fa_records": (
                request.delivery_otp_verified,
                "2FA/OTP verification on record" if request.delivery_otp_verified else "No 2FA records",
            ),
            "customer_login_history": (
                request.customer_login_post_delivery,
                "Customer logged in after delivery" if request.customer_login_post_delivery else "No post-delivery login detected",
            ),
            "customer_communication": (
                request.customer_email_hash,
                "Customer communication records available" if request.customer_email_hash else "No communication records",
            ),
            "product_description": (
                request.product_category,
                f"Product category: {request.product_category}" if request.product_category else "No product description",
            ),
            "product_photos": (False, "Product photos not provided in payload"),
            "return_policy": (True, "Standard 7-day return policy applies"),
            "transaction_receipt": (
                request.order_amount is not None,
                f"Transaction receipt: ₹{request.order_amount:,.2f}" if request.order_amount else "No receipt",
            ),
            "authorization_log": (
                request.payment_method,
                f"Authorization via {request.payment_method}" if request.payment_method else "No auth log",
            ),
            "approval_code": (
                bool(request.payment_method and request.payment_method.upper() != "COD"),
                "Approval code on file" if (request.payment_method and request.payment_method.upper() != "COD") else "COD — no approval code",
            ),
            "avs_cvv_match": (
                request.payment_method in ("credit_card", "debit_card"),
                "AVS/CVV match confirmed" if request.payment_method in ("credit_card", "debit_card") else "N/A for payment method",
            ),
            "pos_entry_mode": (True, "E-commerce transaction (card-not-present)"),
            "upi_transaction_id": (
                request.payment_method == "UPI",
                "UPI transaction ID available" if request.payment_method == "UPI" else "N/A — not a UPI transaction",
            ),
            "device_id": (
                request.device_fingerprint,
                f"Device ID: {request.device_fingerprint}" if request.device_fingerprint else "No device ID",
            ),
            "transaction_timestamp": (True, "Transaction timestamp on record"),
            "delivery_partner_logs": (
                request.delivery_tracking_id,
                f"Delivery partner logs via {request.delivery_tracking_id}" if request.delivery_tracking_id else "No delivery partner logs",
            ),
            "warehouse_dispatch_record": (
                request.delivery_tracking_id,
                f"Warehouse dispatch record ({request.delivery_tracking_id})" if request.delivery_tracking_id else "No dispatch record",
            ),
        }

        items = []
        for evidence_type in required:
            if evidence_type in evidence_map:
                is_available, detail = evidence_map[evidence_type]
                status = "found" if is_available else "missing"
            else:
                status = "missing"
                detail = f"Evidence type '{evidence_type}' not mapped"
            items.append(EvidenceItem(evidence_type=evidence_type, status=status, detail=detail))
        return items

    def _calculate_win_probability(
        self,
        evidence_items: list[EvidenceItem],
        request: ChargebackRequest,
        evidence_completeness: float,
    ) -> float:
        prob = evidence_completeness * 0.7
        if request.delivery_confirmed and request.delivery_otp_verified:
            prob += 0.15
        if request.customer_login_post_delivery:
            prob += 0.10
        if request.return_requested:
            prob -= 0.20
        if request.customer_ip and request.device_fingerprint:
            prob += 0.05
        return max(0.05, min(0.95, round(prob, 2)))

    def _calculate_deadline(self, reason_code: str, filed_date_str: Optional[str]) -> tuple[str, int]:
        reason_info = REASON_CODES.get(reason_code, {})
        deadline_days = reason_info.get("deadline_days", 30)

        if filed_date_str:
            try:
                filed_date = datetime.fromisoformat(filed_date_str)
                if filed_date.tzinfo is None:
                    filed_date = filed_date.replace(tzinfo=timezone.utc)
            except ValueError:
                filed_date = datetime.now(timezone.utc)
        else:
            filed_date = datetime.now(timezone.utc)

        deadline = filed_date + timedelta(days=deadline_days)
        now = datetime.now(timezone.utc)
        days_remaining = max(0, (deadline - now).days)
        return deadline.strftime("%Y-%m-%d"), days_remaining

    async def _generate_letter(
        self,
        request: ChargebackRequest,
        evidence_items: list[EvidenceItem],
        reason_info: dict,
        win_probability: float,
    ) -> tuple[str, str, bool, list[str], float, str]:
        evidence_summary = "\n".join([
            f"  {'[VERIFIED]' if e.status == 'found' else '[MISSING]'} {e.evidence_type}: {e.detail}"
            for e in evidence_items
        ])
        reason_details_safe = json.dumps(reason_info, indent=2, default=str).replace("{", "{{").replace("}", "}}")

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
            win_probability=f"{win_probability:.0%}",
        )

        llm_res = await self.llm_gateway.generate(
            model=self.model_name,
            system_prompt=CHARGEBACK_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.2,
            max_tokens=1500,
            timeout_sec=CHARGEBACK_TIMEOUT_SEC,
        )

        if llm_res.ok:
            parsed = self._parse_json(llm_res.text)
            candidate = str(parsed["letter"]) if "letter" in parsed else llm_res.text.strip()
            if candidate:
                passed, violations, citation_ratio = verify_letter_groundedness(
                    candidate, evidence_items, request
                )
                if passed:
                    return candidate, self.model_name, True, [], citation_ratio, llm_res.circuit_state

                # Hallucination blocked -> fail over to deterministic grounded template
                logger.warning("Blocked hallucinated dispute letter: %s", violations)
                fallback = self._fallback_letter(request, evidence_items, reason_info)
                _, _, fb_ratio = verify_letter_groundedness(fallback, evidence_items, request)
                return (
                    fallback,
                    f"{self.model_name} (hallucination-blocked -> grounded-template)",
                    False,
                    violations,
                    fb_ratio,
                    llm_res.circuit_state,
                )

        fallback = self._fallback_letter(request, evidence_items, reason_info)
        passed, violations, citation_ratio = verify_letter_groundedness(fallback, evidence_items, request)
        return (
            fallback,
            f"grounded-template (llm_{llm_res.circuit_state.lower()})",
            passed,
            violations,
            citation_ratio,
            llm_res.circuit_state,
        )

    def _fallback_letter(
        self,
        request: ChargebackRequest,
        evidence_items: list[EvidenceItem],
        reason_info: dict,
    ) -> str:
        """Deterministic grounded dispute template referencing strictly verified fields."""
        found_evidence = [e for e in evidence_items if e.status == "found"]
        missing_evidence = [e for e in evidence_items if e.status == "missing"]

        evidence_text = "\n".join(
            f"  [OK] {e.evidence_type}: {e.detail}" for e in found_evidence
        ) or "  None"
        missing_text = "\n".join(
            f"  [--] {e.evidence_type}: {e.detail}" for e in missing_evidence
        ) or "  None"

        amount_str = f"Rs.{request.order_amount:,.2f}" if request.order_amount is not None else "N/A"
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
            f"Merchant:    {merchant}",
            f"Order ID:    {order_id}",
            f"Dispute:     {description}",
            f"Reason Code: {reason_code} ({network})",
            f"Amount:      {amount_str}",
        ]
        if request.delivery_tracking_id:
            lines.append(f"Tracking ID: {request.delivery_tracking_id}")
        if request.customer_ip:
            lines.append(f"Client IP:   {request.customer_ip}")

        lines.extend([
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
            f"We respectfully dispute the chargeback filed under reason code {reason_code}",
            f"({description}) for Order {order_id}.",
            "",
            "Based strictly on the verified transaction records itemized above, the order was",
            "authorized and fulfilled according to our terms. We request this dispute be",
            "resolved in the merchant's favour.",
            "",
            "Sincerely,",
            merchant,
            "================================================================",
            "[Auto-generated by RiskCheck | Grounded Template Mode]",
        ])
        return "\n".join(lines)

    def _parse_json(self, raw: str) -> dict:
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
