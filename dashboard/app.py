"""
RiskCheck — Streamlit Dashboard
Merchant fraud screening and chargeback defense dashboard
"""
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time

# ─── Page Config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="RiskCheck",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ─── Custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    .main > div { padding-top: 1rem; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        color: white;
    }
    .metric-card h3 { margin: 0; font-size: 0.85rem; color: #a0a0c0; }
    .metric-card h1 { margin: 0.3rem 0; font-size: 2rem; }
    .risk-low { color: #2ecc71; }
    .risk-medium { color: #f39c12; }
    .risk-high { color: #e74c3c; }
    .risk-critical { color: #ff0040; }
    .evidence-found { color: #2ecc71; }
    .evidence-missing { color: #e74c3c; }
    .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
    .stTabs [data-baseweb="tab"] {
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] { font-size: 1.5rem; }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ────────────────────────────────────────────────

def api_call(method, endpoint, **kwargs):
    """Make API call with error handling."""
    try:
        url = f"{API_BASE}{endpoint}"
        if method == "GET":
            resp = requests.get(url, params=kwargs.get("params"), timeout=300)
        else:
            resp = requests.post(url, json=kwargs.get("json"), params=kwargs.get("params"), timeout=300)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to API. Start the backend: `uvicorn app.main:app --port 8000`")
        return None
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


def risk_color(band):
    """Return color for risk band."""
    colors = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c", "CRITICAL": "#ff0040"}
    return colors.get(band, "#888")


def metric_card(label, value, delta=None, color=None):
    """Render a styled metric card."""
    color_style = f'color: {color};' if color else ''
    delta_html = f'<p style="font-size:0.8rem; margin:0; {color_style}">{delta}</p>' if delta else ''
    st.markdown(f"""
    <div class="metric-card">
        <h3>{label}</h3>
        <h1 style="{color_style}">{value}</h1>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("# 🛡️ RiskCheck")
    st.markdown("*Merchant Fraud & Chargeback Defense*")
    st.divider()

    page = st.radio(
        "Navigation",
        ["📊 Overview", "🎯 Risk Scorer", "📝 Dispute Engine", "📈 Evaluation"],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("### ⚙️ Settings")

    # Check API health
    health = api_call("GET", "/api/health")
    if health:
        st.success("✅ API Connected")
    else:
        st.error("❌ API Offline")

    st.divider()
    st.markdown("### 🗄️ Data Management")
    if st.button("🔄 Generate Synthetic Data", use_container_width=True):
        with st.spinner("Generating 10,000 transactions..."):
            result = api_call("POST", "/api/generate-data")
            if result:
                st.success(f"✅ Generated {result['transactions']} transactions")
                st.info(f"Fraud rate: {result['fraud_rate']}%")
                st.rerun()

    st.divider()
    st.caption("RiskCheck • Defense-Only Risk & Dispute Pipeline")
    st.caption("On-premise • Local LLM • Rule Fallback")


# ─── Overview Page ───────────────────────────────────────────────────

if page == "📊 Overview":
    st.markdown("## 📊 Dashboard Overview")

    # Fetch transactions
    txns = api_call("GET", "/api/transactions", params={"limit": 1000})

    if not txns:
        st.info("No transactions yet. Click **Generate Synthetic Data** in the sidebar.")
        st.stop()

    df = pd.DataFrame(txns)

    # KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        metric_card("Total Transactions", f"{len(df):,}")
    with col2:
        fraud_rate = df['is_fraud'].mean() * 100 if 'is_fraud' in df.columns else 0
        metric_card("Fraud Rate", f"{fraud_rate:.1f}%", color="#e74c3c")
    with col3:
        scored = df[df['risk_score'].notna()]
        avg_score = scored['risk_score'].mean() if len(scored) > 0 else 0
        metric_card("Avg Risk Score", f"{avg_score:.0f}")
    with col4:
        high_risk = len(df[df['risk_band'].isin(['HIGH', 'CRITICAL'])]) if 'risk_band' in df.columns else 0
        metric_card("High Risk Orders", f"{high_risk}", color="#e74c3c")
    with col5:
        total_value = df['order_amount'].sum()
        metric_card("Total Value", f"₹{total_value/100000:.1f}L")

    st.divider()

    # Two column layout
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### 📋 Recent Transactions")

        display_df = df.head(50)[['id', 'order_amount', 'product_category',
                                   'payment_method', 'city_tier', 'is_fraud',
                                   'risk_score', 'risk_band']].copy()
        display_df.columns = ['ID', 'Amount (₹)', 'Category', 'Payment',
                             'City Tier', 'Fraud?', 'Risk Score', 'Risk Band']

        # Color the dataframe
        def highlight_risk(row):
            if row.get('Risk Band') == 'CRITICAL':
                return ['background-color: #3d0011'] * len(row)
            elif row.get('Risk Band') == 'HIGH':
                return ['background-color: #3d1100'] * len(row)
            elif row.get('Risk Band') == 'MEDIUM':
                return ['background-color: #3d3100'] * len(row)
            return [''] * len(row)

        st.dataframe(
            display_df.style.apply(highlight_risk, axis=1),
            use_container_width=True,
            height=400
        )

    with col_right:
        st.markdown("### 📊 Risk Distribution")

        if 'risk_band' in df.columns and df['risk_band'].notna().any():
            band_counts = df['risk_band'].value_counts()
            colors = {'LOW': '#2ecc71', 'MEDIUM': '#f39c12', 'HIGH': '#e74c3c', 'CRITICAL': '#ff0040'}
            fig_pie = px.pie(
                values=band_counts.values,
                names=band_counts.index,
                color=band_counts.index,
                color_discrete_map=colors,
                hole=0.4
            )
            fig_pie.update_layout(
                height=250,
                margin=dict(t=20, b=20, l=20, r=20),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("### 🔥 Risk by Category")
        if 'is_fraud' in df.columns:
            cat_fraud = df.groupby('product_category')['is_fraud'].mean().sort_values(ascending=True)
            fig_bar = px.bar(
                x=cat_fraud.values * 100,
                y=cat_fraud.index,
                orientation='h',
                labels={'x': 'Fraud Rate (%)', 'y': ''},
                color=cat_fraud.values,
                color_continuous_scale='RdYlGn_r',
            )
            fig_bar.update_layout(
                height=300,
                margin=dict(t=20, b=20, l=20, r=20),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                showlegend=False,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # Heatmap
    st.divider()
    st.markdown("### 🗺️ Risk Heatmap: Category × Payment Method")
    if 'is_fraud' in df.columns:
        heatmap_data = df.pivot_table(
            index='product_category', columns='payment_method',
            values='is_fraud', aggfunc='mean'
        ).fillna(0) * 100

        fig_heat = px.imshow(
            heatmap_data,
            labels=dict(x="Payment Method", y="Category", color="Fraud Rate (%)"),
            color_continuous_scale="RdYlGn_r",
            aspect="auto"
        )
        fig_heat.update_layout(
            height=400,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
        )
        st.plotly_chart(fig_heat, use_container_width=True)


# ─── Risk Scorer Page ────────────────────────────────────────────────

elif page == "🎯 Risk Scorer":
    st.markdown("## 🎯 Return Risk Scorer")
    st.markdown("Score a transaction for return/refund fraud risk in real-time.")

    col_form, col_result = st.columns([2, 3])

    with col_form:
        st.markdown("### Transaction Details")
        with st.form("score_form"):
            txn_id = st.text_input("Transaction ID", value=f"DEMO-{int(time.time())}")
            order_amount = st.number_input("Order Amount (₹)", value=5000.0, min_value=0.0, step=100.0)
            product_category = st.selectbox("Product Category", [
                "electronics", "fashion_clothing", "fashion_footwear",
                "mobile_phones", "home_appliances", "beauty_personal_care",
                "books", "grocery_food", "jewellery", "sports_fitness"
            ])
            payment_method = st.selectbox("Payment Method", [
                "COD", "UPI", "credit_card", "debit_card", "wallet", "net_banking"
            ])

            col_a, col_b = st.columns(2)
            with col_a:
                return_rate = st.slider("Customer Return Rate", 0.0, 1.0, 0.1, 0.05)
                dispute_count = st.number_input("Prior Disputes", value=0, min_value=0)
                account_age = st.number_input("Account Age (days)", value=90, min_value=0)
            with col_b:
                orders_30d = st.number_input("Orders Last 30 Days", value=2, min_value=0)
                first_order = st.checkbox("First Order?")
                city_tier = st.selectbox("City Tier", ["Tier1", "Tier2", "Tier3"])

            discount = st.slider("Discount %", 0.0, 60.0, 0.0, 5.0)
            multi_high_value = st.checkbox("Multiple High-Value Items?")
            time_of_day = st.selectbox("Time of Day", ["morning", "afternoon", "evening", "night"])

            submitted = st.form_submit_button("🔍 Score Transaction", use_container_width=True)

    with col_result:
        if submitted:
            payload = {
                "transaction_id": txn_id,
                "order_amount": order_amount,
                "product_category": product_category,
                "payment_method": payment_method,
                "customer_return_rate": return_rate,
                "customer_dispute_count": dispute_count,
                "customer_account_age_days": account_age,
                "orders_last_30_days": orders_30d,
                "first_order": first_order,
                "delivery_pincode_tier": city_tier,
                "time_of_day": time_of_day,
                "basket_has_multiple_high_value": multi_high_value,
                "discount_percentage": discount,
            }

            with st.spinner("🧠 Analyzing with phi4-mini..."):
                result = api_call("POST", "/api/score", json=payload)

            if result:
                band = result['risk_band']
                score = result['risk_score']
                color = risk_color(band)

                st.markdown("### Risk Assessment")

                # Score gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1},
                        'bar': {'color': color},
                        'steps': [
                            {'range': [0, 35], 'color': 'rgba(46,204,113,0.2)'},
                            {'range': [35, 65], 'color': 'rgba(243,156,18,0.2)'},
                            {'range': [65, 85], 'color': 'rgba(231,76,60,0.2)'},
                            {'range': [85, 100], 'color': 'rgba(255,0,64,0.2)'},
                        ],
                        'threshold': {
                            'line': {'color': "white", 'width': 4},
                            'thickness': 0.8,
                            'value': score,
                        },
                    },
                    title={'text': f"Risk Band: {band}", 'font': {'size': 18, 'color': color}},
                ))
                fig_gauge.update_layout(
                    height=250,
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white', size=16),
                    margin=dict(t=60, b=20, l=30, r=30),
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

                # Details
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### ⚠️ Risk Reasons")
                    for i, reason in enumerate(result.get('top_reasons', []), 1):
                        st.markdown(f"**{i}.** {reason}")

                with col2:
                    st.markdown("#### 💡 Recommended Action")
                    st.info(result.get('recommended_action', 'N/A'))
                    st.markdown(f"**FP Cost:** {result.get('false_positive_cost', 'N/A')}")
                    st.markdown(f"**Inference:** {result.get('inference_time_ms', 0):.0f} ms")
                    st.markdown(f"**Model:** `{result.get('model_used', 'N/A')}`")
        else:
            st.markdown("### 👈 Fill in transaction details and click Score")
            st.markdown("""
            The risk scorer uses **phi4-mini** to analyze transaction features
            and assign a fraud risk score from 0-100.

            **Risk Bands:**
            - 🟢 **LOW** (0-35): Fulfill normally
            - 🟡 **MEDIUM** (36-65): Flag for monitoring
            - 🔴 **HIGH** (66-85): Force prepaid, disable COD
            - 🚨 **CRITICAL** (86-100): Reject + alert merchant
            """)


# ─── Dispute Engine Page ─────────────────────────────────────────────

elif page == "📝 Dispute Engine":
    st.markdown("## 📝 Chargeback Evidence Engine")
    st.markdown("Auto-generate dispute response letters with evidence analysis.")

    col_form, col_result = st.columns([2, 3])

    with col_form:
        st.markdown("### Dispute Details")
        with st.form("dispute_form"):
            txn_id = st.text_input("Transaction ID", value=f"TXN-{int(time.time())}")
            order_id = st.text_input("Order ID", value=f"ORD-2024-{int(time.time()) % 100000}")
            merchant_name = st.text_input("Merchant Name", value="Sharma Electronics Pvt Ltd")

            reason_code = st.selectbox("Reason Code", [
                "4853 — Item Not as Described (Visa)",
                "4855 — Merchandise Not Received (Visa)",
                "4837 — No Cardholder Authorization (Visa)",
                "4808 — Authorization-Related (Visa)",
                "4863 — Cardholder Doesn't Recognize (Visa)",
                "RuPay-001 — Unauthorized Transaction (RuPay)",
                "RuPay-002 — Goods Not Received (RuPay)",
            ])

            st.divider()
            st.markdown("**Order Evidence (Optional)**")
            order_amount = st.number_input("Order Amount (₹)", value=18500.0, min_value=0.0)
            product_category = st.text_input("Product Category", value="electronics")
            payment_method = st.selectbox("Payment Method", [
                "credit_card", "debit_card", "UPI", "COD", "wallet"
            ], key="dispute_pm")

            st.divider()
            st.markdown("**Delivery Evidence**")
            tracking_id = st.text_input("Tracking ID", value="DLVY-2847291")
            delivery_confirmed = st.checkbox("Delivery Confirmed?", value=True)
            delivery_otp = st.checkbox("OTP Verified?", value=True)
            delivery_date = st.text_input("Delivery Date", value="2024-10-28")

            st.divider()
            st.markdown("**Customer Evidence**")
            customer_ip = st.text_input("Customer IP", value="103.21.244.67")
            device_fp = st.text_input("Device Fingerprint", value="Android-Samsung-SM-A536B")
            login_post_delivery = st.checkbox("Customer Logged In Post-Delivery?", value=True)
            return_requested = st.checkbox("Return Requested?", value=False)

            submitted = st.form_submit_button("⚔️ Generate Dispute Response", use_container_width=True)

    with col_result:
        if submitted:
            code = reason_code.split(" — ")[0]
            payload = {
                "transaction_id": txn_id,
                "order_id": order_id,
                "reason_code": code,
                "merchant_name": merchant_name,
                "order_amount": order_amount,
                "product_category": product_category,
                "payment_method": payment_method,
                "delivery_tracking_id": tracking_id,
                "delivery_confirmed": delivery_confirmed,
                "delivery_otp_verified": delivery_otp,
                "delivery_date": delivery_date,
                "customer_ip": customer_ip,
                "device_fingerprint": device_fp,
                "customer_login_post_delivery": login_post_delivery,
                "return_requested": return_requested,
            }

            with st.spinner("⚔️ Generating dispute response with qwen3:8b..."):
                result = api_call("POST", "/api/dispute", json=payload)

            if result:
                # Header
                st.markdown(f"### 📋 Dispute Response — {result.get('reason_code', 'N/A')}")
                st.markdown(f"**{result.get('reason_description', '')}** ({result.get('network', '')})")

                # Key metrics
                c1, c2, c3 = st.columns(3)
                with c1:
                    win_prob = result.get('win_probability', 0)
                    win_color = '#2ecc71' if win_prob >= 0.7 else '#f39c12' if win_prob >= 0.4 else '#e74c3c'
                    metric_card("Win Probability", f"{win_prob:.0%}", color=win_color)
                with c2:
                    completeness = result.get('evidence_completeness', 0)
                    metric_card("Evidence Complete", f"{completeness:.0%}")
                with c3:
                    days = result.get('days_remaining', 0)
                    deadline_color = '#e74c3c' if days < 7 else '#f39c12' if days < 15 else '#2ecc71'
                    metric_card("Days Remaining", str(days), color=deadline_color)

                st.markdown(f"**Filing Deadline:** {result.get('filing_deadline', 'N/A')}")
                st.markdown(f"**Ops Time Saved:** {result.get('ops_time_saved_minutes', 0):.0f} minutes")
                st.markdown(f"**Generation Time:** {result.get('generation_time_seconds', 0):.1f} seconds")

                st.divider()

                # Evidence checklist
                st.markdown("### ✅ Evidence Checklist")
                for item in result.get('evidence_items', []):
                    status = item.get('status', 'missing')
                    icon = '✅' if status == 'found' else '❌' if status == 'missing' else '⚠️'
                    st.markdown(f"{icon} **{item.get('evidence_type', '')}**: {item.get('detail', '')}")

                st.divider()

                # Dispute letter
                st.markdown("### 📄 Dispute Response Letter")
                with st.expander("View Full Letter", expanded=True):
                    st.code(result.get('dispute_letter', 'No letter generated'), language=None)

        else:
            st.markdown("### 👈 Fill in dispute details and click Generate")
            st.markdown("""
            The evidence engine uses **qwen3:8b** to generate formal
            dispute response letters formatted for Visa/RuPay standards.

            **What it does:**
            1. 📋 Collects available evidence from order data
            2. 📊 Scores evidence completeness per reason code
            3. 🎯 Calculates win probability
            4. ✍️ Generates formatted dispute letter
            5. ⏰ Tracks filing deadlines
            """)


# ─── Evaluation Page ─────────────────────────────────────────────────

elif page == "📈 Evaluation":
    st.markdown("## 📈 Model Evaluation")
    st.markdown("Evaluate risk scorer performance on the held-out test set.")

    # Controls
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])
    with col_ctrl1:
        threshold = st.slider("Risk Score Threshold", 0, 100, 50, 5,
                             help="Transactions with score ≥ threshold are classified as fraud")
    with col_ctrl2:
        run_eval = st.button("🚀 Run Full Evaluation", use_container_width=True)
    with col_ctrl3:
        load_cached = st.button("📂 Load Cached Metrics", use_container_width=True)

    if run_eval:
        with st.spinner("⏳ Scoring test set with phi4-mini... This may take a few minutes."):
            result = api_call("POST", "/api/evaluate", params={"threshold": threshold})

        if result:
            st.session_state['eval_metrics'] = result
            st.success("✅ Evaluation complete!")

    if load_cached:
        result = api_call("GET", "/api/metrics", params={"threshold": threshold})
        if result:
            st.session_state['eval_metrics'] = result

    if 'eval_metrics' in st.session_state:
        m = st.session_state['eval_metrics']

        # Classification Metrics
        st.markdown("### 📊 Classification Metrics")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            prec = m.get('precision', 0)
            metric_card("Precision", f"{prec:.3f}",
                       color='#2ecc71' if prec >= 0.8 else '#e74c3c')
        with c2:
            rec = m.get('recall', 0)
            metric_card("Recall", f"{rec:.3f}",
                       color='#2ecc71' if rec >= 0.75 else '#e74c3c')
        with c3:
            f1 = m.get('f1_score', 0)
            metric_card("F1 Score", f"{f1:.3f}",
                       color='#2ecc71' if f1 >= 0.77 else '#e74c3c')
        with c4:
            auroc = m.get('auroc', 0)
            metric_card("AUROC", f"{auroc:.3f}" if auroc else "N/A",
                       color='#2ecc71' if auroc and auroc >= 0.85 else '#f39c12')
        with c5:
            fpr = m.get('false_positive_rate', 0)
            metric_card("FP Rate", f"{fpr:.3f}",
                       color='#2ecc71' if fpr <= 0.12 else '#e74c3c')

        st.divider()

        # Financial Impact
        st.markdown("### 💰 Financial Impact (₹)")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            metric_card("FP Cost (Lost Sales)", f"₹{m.get('fp_cost_inr', 0):,.0f}", color="#e74c3c")
        with f2:
            metric_card("TP Savings (Caught)", f"₹{m.get('tp_savings_inr', 0):,.0f}", color="#2ecc71")
        with f3:
            metric_card("FN Loss (Missed)", f"₹{m.get('fn_loss_inr', 0):,.0f}", color="#f39c12")
        with f4:
            net = m.get('net_impact_inr', 0)
            metric_card("Net Impact", f"₹{net:,.0f}",
                       color='#2ecc71' if net > 0 else '#e74c3c')

        st.divider()

        # Confusion Matrix
        col_cm, col_detail = st.columns([1, 1])

        with col_cm:
            st.markdown("### 🔢 Confusion Matrix")
            tp = m.get('true_positives', 0)
            fp = m.get('false_positives', 0)
            tn = m.get('true_negatives', 0)
            fn = m.get('false_negatives', 0)

            cm_data = [[tn, fp], [fn, tp]]
            fig_cm = px.imshow(
                cm_data,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Legit', 'Fraud'],
                y=['Legit', 'Fraud'],
                color_continuous_scale='Blues',
                text_auto=True,
            )
            fig_cm.update_layout(
                height=350,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white', size=14),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_detail:
            st.markdown("### 📋 Detailed Breakdown")
            detail_data = {
                "Metric": [
                    "Total Test Samples", "Fraud Samples", "Legit Samples",
                    "True Positives", "False Positives",
                    "True Negatives", "False Negatives",
                    "Threshold Used"
                ],
                "Value": [
                    m.get('total_test_samples', 0),
                    m.get('fraud_samples', 0),
                    m.get('legit_samples', 0),
                    tp, fp, tn, fn,
                    m.get('threshold_used', 50)
                ]
            }
            st.dataframe(pd.DataFrame(detail_data), use_container_width=True, hide_index=True)

            st.markdown("### 📌 Target vs Actual")
            targets = {
                "Metric": ["Precision", "Recall", "F1", "AUROC", "FP Rate"],
                "Target": ["≥ 0.80", "≥ 0.75", "≥ 0.77", "≥ 0.85", "≤ 0.12"],
                "Actual": [
                    f"{m.get('precision', 0):.3f}",
                    f"{m.get('recall', 0):.3f}",
                    f"{m.get('f1_score', 0):.3f}",
                    f"{m.get('auroc', 0):.3f}" if m.get('auroc') else "N/A",
                    f"{m.get('false_positive_rate', 0):.3f}",
                ],
                "Status": [
                    "✅" if m.get('precision', 0) >= 0.8 else "❌",
                    "✅" if m.get('recall', 0) >= 0.75 else "❌",
                    "✅" if m.get('f1_score', 0) >= 0.77 else "❌",
                    "✅" if m.get('auroc', 0) and m.get('auroc', 0) >= 0.85 else "❌",
                    "✅" if m.get('false_positive_rate', 0) <= 0.12 else "❌",
                ]
            }
            st.dataframe(pd.DataFrame(targets), use_container_width=True, hide_index=True)

    else:
        st.info("Click **Run Full Evaluation** to score the test set, or **Load Cached Metrics** to view previous results.")

        st.markdown("""
        ### What happens during evaluation?
        1. 📊 All test-set transactions (20% held out) are scored by the risk model
        2. 🎯 Each score is compared against the ground truth fraud label
        3. 📈 Precision, Recall, F1, AUROC are computed
        4. 💰 ₹ financial impact is calculated (FP cost, TP savings, net impact)
        5. 📋 Results are displayed with confusion matrix
        """)
