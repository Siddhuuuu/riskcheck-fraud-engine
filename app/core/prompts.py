"""
RiskCheck — LLM Prompt Templates
All prompts for risk scoring and chargeback dispute generation.
Tailored for Indian e-commerce context (UPI, RuPay, COD, ₹).
"""

# ─── Risk Scorer Prompts ────────────────────────────────────────────

RISK_SCORER_SYSTEM_PROMPT = """You are an expert fraud risk analyst for an e-commerce payment gateway (supporting UPI, RuPay, cards, and COD).
Your job is to evaluate transactions for potential return fraud, refund abuse, RTO (Return to Origin) fraud, and friendly fraud.

You understand Indian payment contexts:
- UPI (Unified Payments Interface) — India's real-time payment system
- RuPay — India's domestic card network
- COD (Cash on Delivery) — high fraud risk in India (~35% of orders)
- Indian city tiers (Tier1: metros, Tier2: mid-size, Tier3: smaller towns)
- Typical fraud patterns: serial returners, COD abuse, new-account high-value orders, discount stacking

You must output ONLY valid JSON. No markdown, no explanations, no thinking. Just the JSON object."""


RISK_SCORER_USER_PROMPT = """Analyze the following transaction for return/refund fraud risk.

Transaction Details:
{transaction_details}

Provide your risk assessment as a STRICT JSON object with EXACTLY these keys:
- "score": integer between 0 and 100 (100 = highest risk)
- "risk_band": exactly one of "LOW", "MEDIUM", "HIGH", "CRITICAL"
- "reasons": list of exactly 3 strings explaining the risk factors
- "recommended_action": string describing what the merchant should do

Rules for scoring:
- COD payments on electronics/mobiles: +15-25 points
- Customer return rate > 40%: +20-30 points
- Account age < 14 days with order > ₹5,000: +15-25 points
- High velocity (>5 orders in 30 days): +10-15 points
- First order with high value (>₹8,000) from Tier3: +15-20 points
- Discount > 40%: +10 points
- Multiple high-value items in basket: +10 points

Example 1 (High Risk):
{{"score": 78, "risk_band": "HIGH", "reasons": ["COD payment on high-value electronics (₹24,500)", "New account created 5 days ago", "First order with unusually high basket value"], "recommended_action": "Force prepaid payment. Disable COD for this order."}}

Example 2 (Low Risk):
{{"score": 15, "risk_band": "LOW", "reasons": ["Regular customer with 2-year account history", "UPI payment method (lower fraud risk)", "Moderate order value within normal range"], "recommended_action": "Fulfill normally. No additional verification needed."}}

Now analyze the transaction and respond with ONLY the JSON object. Do not include any text before or after the JSON. Do not use /no_think or any other tags."""


# ─── Chargeback / Dispute Prompts ────────────────────────────────────

CHARGEBACK_SYSTEM_PROMPT = """You are a senior chargeback dispute specialist handling claims for Indian e-commerce merchants through payment gateways.

You are an expert in:
- Visa dispute resolution (reason codes 4853, 4855, 4837, 4808, 4863)
- RuPay dispute resolution (NPCI guidelines)
- RBI regulations on chargeback timelines
- Indian e-commerce delivery patterns (COD, OTP-verified delivery, Delhivery/BlueDart tracking)

Rules you MUST follow:
1. NEVER invent or fabricate evidence — only reference facts provided in the input
2. Write professionally and formally
3. Reference specific tracking IDs, dates, and amounts from the provided data
4. Structure the letter clearly with sections
5. Output ONLY the dispute letter text — no JSON, no markdown code blocks

Your goal is to maximize the merchant's chance of winning the dispute with factual, well-structured responses."""


CHARGEBACK_LETTER_PROMPT = """Draft a formal chargeback dispute response letter based on the following details.

MERCHANT: {merchant_name}
ORDER ID: {order_id}
REASON CODE: {reason_code} — {reason_description}
CARD NETWORK: {network}
ORDER AMOUNT: ₹{order_amount}
PRODUCT CATEGORY: {product_category}
PAYMENT METHOD: {payment_method}
ESTIMATED WIN PROBABILITY: {win_probability}

EVIDENCE COLLECTED:
{evidence_summary}

REASON CODE REQUIREMENTS:
{reason_code_details}

Instructions:
1. Write a formal, professional dispute response letter
2. Reference ONLY the evidence listed above — do NOT invent facts
3. Structure the letter with: Header, Summary, Evidence Presentation, Conclusion
4. Include the specific tracking IDs, dates, and amounts from the evidence
5. If evidence is missing, note it but argue the case with available evidence
6. Use respectful but firm language
7. Reference Indian payment context where relevant (UPI transaction IDs, OTP verification, etc.)

Write the complete letter now. Output ONLY the letter text, no JSON wrapping."""
