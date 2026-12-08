import requests
import json

payload = {
    'transaction_id': 'TXN-TEST-001',
    'order_id': 'ORD-2024-487291',
    'reason_code': '4855',
    'merchant_name': 'Sharma Electronics Pvt Ltd',
    'order_amount': 18500.0,
    'product_category': 'electronics',
    'payment_method': 'credit_card',
    'delivery_tracking_id': 'DLVY-2847291',
    'delivery_confirmed': True,
    'delivery_otp_verified': True,
    'delivery_date': '2024-10-28',
    'customer_ip': '103.21.244.67',
    'device_fingerprint': 'Android-Samsung-SM-A536B',
    'customer_login_post_delivery': True,
    'return_requested': False
}

r = requests.post('http://localhost:8000/api/dispute', json=payload, timeout=120)
print('Status:', r.status_code)

if r.status_code == 200:
    d = r.json()
    print('Win probability:', d['win_probability'])
    print('Evidence completeness:', d['evidence_completeness'])
    print('Network:', d['network'])
    print('Filing deadline:', d['filing_deadline'])
    print('Days remaining:', d['days_remaining'])
    print('Generation time:', d['generation_time_seconds'], 'sec')
    print('Ops time saved:', d['ops_time_saved_minutes'], 'min')
    print('\nEvidence items:')
    for e in d['evidence_items']:
        etype = e['evidence_type']
        status = e['status']
        icon = '[OK]' if status == 'found' else '[MISSING]'
        print(f'  {icon} {etype}: {e["detail"][:60]}')
    print('\n--- DISPUTE LETTER (first 600 chars) ---')
    print(d['dispute_letter'][:600])
else:
    print('ERROR:', r.text[:800])
