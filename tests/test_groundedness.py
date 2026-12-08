"""
Chargeback Groundedness & Zero-Fabrication Verification Tests.
Ensures LLM-hallucinated OTP/tracking/IP claims are automatically caught and blocked.
"""
import asyncio

from app.core.chargeback_engine import ChargebackEngine, verify_letter_groundedness
from app.core.llm_client import LLMCallResult
from app.models.schemas import ChargebackRequest, EvidenceItem


def test_detects_hallucinated_otp_and_tracking():
    req = ChargebackRequest(
        transaction_id="TX-1",
        order_id="ORD-9911",
        reason_code="4855",
        merchant_name="Acme Store",
        delivery_confirmed=False,
        delivery_otp_verified=False,
        delivery_tracking_id=None,
        customer_ip=None,
    )
    items = [EvidenceItem(evidence_type="delivery_signature_or_otp", status="missing", detail="No OTP")]

    hallucinated = (
        "Dear Team, Order ORD-9911 had OTP-verified delivery and carrier confirmed delivery "
        "under tracking ID DLVY-998877 from client IP 10.20.30.40."
    )
    passed, violations, _ = verify_letter_groundedness(hallucinated, items, req)
    assert passed is False
    assert len(violations) >= 3


def test_chargeback_engine_blocks_hallucinated_llm_and_returns_grounded_template():
    class FakeHallucinatingGateway:
        async def generate(self, **kwargs):
            return LLMCallResult(
                ok=True,
                text="We confirm ORD-777 was OTP-verified by the buyer.",
                latency_ms=12.0,
                model="fake-llm",
                circuit_state="CLOSED",
            )

    engine = ChargebackEngine(model_name="fake-llm", llm_gateway=FakeHallucinatingGateway())
    req = ChargebackRequest(
        transaction_id="TX-777",
        order_id="ORD-777",
        reason_code="4855",
        merchant_name="RetailCo",
        order_amount=4500.0,
        delivery_confirmed=True,
        delivery_otp_verified=False,  # OTP explicitly missing!
        delivery_tracking_id="DLVY-123456",
    )

    res = asyncio.run(engine.generate_dispute(req))
    assert res.groundedness_passed is False
    assert len(res.hallucination_flags) >= 1
    assert "hallucination-blocked" in res.model_used
    assert "ORD-777" in res.dispute_letter
    assert "DLVY-123456" in res.dispute_letter


def test_unicode_hyphen_citation_and_reason_code_anchor_alignment():
    req = ChargebackRequest(
        transaction_id="TX-101",
        order_id="ORD-101",
        reason_code="4855",
        merchant_name="Apex Electronics",
        delivery_confirmed=True,
        delivery_otp_verified=True,
        delivery_tracking_id="DLVY-2847291",
        customer_ip="49.206.10.12",  # Not part of 4855 prompt evidence items
    )
    items = [
        EvidenceItem(evidence_type="shipping_tracking", status="found", detail="Tracking ID: DLVY-2847291"),
        EvidenceItem(evidence_type="delivery_confirmation", status="found", detail="Delivery confirmed by carrier"),
        EvidenceItem(evidence_type="delivery_signature_or_otp", status="found", detail="OTP-verified delivery"),
        EvidenceItem(evidence_type="carrier_confirmation", status="found", detail="Carrier confirmed via DLVY-2847291"),
        EvidenceItem(evidence_type="customer_communication", status="missing", detail="No communication records"),
    ]
    # Uses U+2011 non-breaking hyphens and U+202F narrow spaces like gpt-oss outputs
    valid_letter = (
        "Response to Visa Reason Code\u202f4855 for Order\u202fORD\u2011101. "
        "Verified shipping tracking DLVY\u20112847291 and OTP\u2011verified delivery. "
        "Customer communication records are not available in the provided records."
    )
    passed, violations, citation_ratio = verify_letter_groundedness(valid_letter, items, req)
    assert passed is True
    assert violations == []
    assert citation_ratio == 1.0


def test_detects_synthetic_pii_carrier_and_outreach_fabrication():
    req = ChargebackRequest(
        transaction_id="TX-102",
        order_id="ORD-102",
        reason_code="4855",
        merchant_name="Apex Electronics",
        delivery_confirmed=True,
        delivery_otp_verified=True,
        delivery_tracking_id="DLVY-2847291",
    )
    items = [
        EvidenceItem(evidence_type="shipping_tracking", status="found", detail="Tracking ID: DLVY-2847291"),
        EvidenceItem(evidence_type="customer_communication", status="missing", detail="No communication records"),
    ]
    hallucinated = (
        "Apex Electronics | Email: support@apexelectronics.in | Phone: +91-124-456-7890. "
        "For ORD-102 under 4855, Delhivery confirmed tracking DLVY-2847291. "
        "We attempted to contact the cardholder post-delivery for a satisfaction check."
    )
    passed, violations, _ = verify_letter_groundedness(hallucinated, items, req)
    assert passed is False
    assert any("email address" in v for v in violations)
    assert any("phone number" in v for v in violations)
    assert any("carrier name" in v for v in violations)
    assert any("outreach" in v for v in violations)
