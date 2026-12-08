"""Debug script to isolate the format specifier error in chargeback engine."""
import asyncio
import sys
import os
sys.path.insert(0, os.getcwd())

from app.models.schemas import ChargebackRequest
from app.core.chargeback_engine import ChargebackEngine

async def test():
    engine = ChargebackEngine()
    
    req = ChargebackRequest(
        transaction_id='TXN-TEST-001',
        order_id='ORD-2024-487291',
        reason_code='4855',
        merchant_name='Sharma Electronics Pvt Ltd',
        order_amount=18500.0,
        product_category='electronics',
        payment_method='credit_card',
        delivery_tracking_id='DLVY-2847291',
        delivery_confirmed=True,
        delivery_otp_verified=True,
        delivery_date='2024-10-28',
        customer_ip='103.21.244.67',
        device_fingerprint='Android-Samsung-SM-A536B',
        customer_login_post_delivery=True,
        return_requested=False
    )
    
    try:
        # Step by step
        from app.config import REASON_CODES
        reason_info = REASON_CODES.get(req.reason_code, {})
        print("1. Reason info:", reason_info.get('description'))
        
        evidence_items = engine._collect_evidence(req, reason_info)
        print("2. Evidence items:", len(evidence_items))
        
        found = sum(1 for e in evidence_items if e.status == 'found')
        completeness = round(found / len(evidence_items), 2) if evidence_items else 0
        print("3. Completeness:", completeness)
        
        win_prob = engine._calculate_win_probability(evidence_items, req, completeness)
        print("4. Win prob:", win_prob)
        
        deadline, days = engine._calculate_deadline(req.reason_code, req.chargeback_filed_date)
        print("5. Deadline:", deadline, "Days:", days)
        
        # This is where error is
        print("6. Generating letter...")
        letter = await engine._generate_letter(req, evidence_items, reason_info, win_prob)
        print("7. Letter generated:", len(letter), "chars")
        print("PREVIEW:", letter[:300])
        
    except Exception as e:
        import traceback
        print("ERROR:", e)
        traceback.print_exc()

asyncio.run(test())
