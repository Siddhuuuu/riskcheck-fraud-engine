import benchmarkData from "../data/benchmarkSummary.json";
import type {
  BenchmarkSummary,
  ChargebackMetrics,
  ChargebackRequest,
  ChargebackResponse,
  EvaluationMetrics,
  HealthResponse,
  RiskBand,
  RiskScoreRequest,
  RiskScoreResponse,
  TransactionRecord,
} from "../types";

const ENV_API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "";

// Lightweight in-memory causal state only used when backend is offline (Demo Sandbox)
const _demoCustCounts = new Map<string, number>();
const _demoDeviceUsers = new Map<string, Set<string>>();
const _demoIpUsers = new Map<string, Set<string>>();

export function getApiBase(): string {
  if (typeof window !== "undefined") {
    const saved = window.localStorage.getItem("riskcheck_api_base");
    if (saved !== null) return saved.replace(/\/$/, "");
  }
  return ENV_API_BASE;
}

export function setApiBase(url: string): void {
  if (typeof window !== "undefined") {
    const trimmed = url.trim().replace(/\/$/, "");
    if (!trimmed) {
      window.localStorage.removeItem("riskcheck_api_base");
    } else {
      window.localStorage.setItem("riskcheck_api_base", trimmed);
    }
  }
}

async function fetchJson<T>(path: string, init?: RequestInit, timeoutMs = 15000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const url = `${getApiBase()}${path}`;
  try {
    const resp = await fetch(url, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers || {}),
      },
      signal: controller.signal,
    });
    if (!resp.ok) {
      const detail = await resp.text().catch(() => resp.statusText);
      throw new Error(`HTTP ${resp.status}: ${detail}`);
    }
    return (await resp.json()) as T;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function checkHealth(): Promise<{ ok: true; data: HealthResponse } | { ok: false; error: string }> {
  try {
    const data = await fetchJson<HealthResponse>("/api/health", undefined, 3500);
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : "Backend offline" };
  }
}

export async function scoreTransaction(
  payload: RiskScoreRequest,
  useDemoSandbox: boolean
): Promise<{ data: RiskScoreResponse; source: "live" | "sandbox" }> {
  if (!useDemoSandbox) {
    try {
      const data = await fetchJson<RiskScoreResponse>("/api/score", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      return { data, source: "live" };
    } catch {
      // Fall through cleanly if user didn't start backend yet
    }
  }
  return { data: simulateScore(payload), source: "sandbox" };
}

export async function generateDispute(
  payload: ChargebackRequest,
  useDemoSandbox: boolean
): Promise<{ data: ChargebackResponse; source: "live" | "sandbox" }> {
  if (!useDemoSandbox) {
    try {
      const data = await fetchJson<ChargebackResponse>("/api/dispute", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      return { data, source: "live" };
    } catch {
      // Fall through cleanly to offline grounded template
    }
  }
  return { data: simulateDispute(payload), source: "sandbox" };
}

export async function fetchBenchmarks(): Promise<BenchmarkSummary> {
  try {
    return await fetchJson<BenchmarkSummary>("/api/benchmarks", undefined, 4000);
  } catch {
    return benchmarkData as BenchmarkSummary;
  }
}

export async function fetchTransactions(params: {
  limit?: number;
  category?: string;
  risk_band?: string;
  is_fraud?: string;
  split?: string;
}): Promise<{ data: TransactionRecord[]; source: "live" | "sandbox" }> {
  const sp = new URLSearchParams();
  sp.set("limit", String(params.limit ?? 80));
  if (params.category) sp.set("category", params.category);
  if (params.risk_band) sp.set("risk_band", params.risk_band);
  if (params.is_fraud === "true" || params.is_fraud === "false") sp.set("is_fraud", params.is_fraud);
  if (params.split) sp.set("split", params.split);
  try {
    const data = await fetchJson<TransactionRecord[]>(`/api/transactions?${sp.toString()}`, undefined, 5000);
    return { data, source: "live" };
  } catch {
    return { data: getSampleTransactions(params), source: "sandbox" };
  }
}

export async function fetchMetrics(threshold: number): Promise<{ data: EvaluationMetrics | null; source: "live" | "sandbox" }> {
  try {
    const data = await fetchJson<EvaluationMetrics>(`/api/metrics?threshold=${threshold}`, undefined, 5000);
    return { data, source: "live" };
  } catch {
    return { data: getOfflineCheckoutMetrics(threshold), source: "sandbox" };
  }
}

export async function runLiveEvaluation(threshold: number): Promise<EvaluationMetrics> {
  return await fetchJson<EvaluationMetrics>(`/api/evaluate?threshold=${threshold}`, { method: "POST" }, 30000);
}

export async function fetchChargebackMetrics(): Promise<ChargebackMetrics | null> {
  try {
    return await fetchJson<ChargebackMetrics>("/api/chargeback-metrics", undefined, 4000);
  } catch {
    return null;
  }
}

// ─── Offline Demo Sandbox Helpers (Transparently Labeled) ──────────────────────

function determineBand(score: number): RiskBand {
  if (score <= 24) return "LOW";
  if (score <= 61) return "MEDIUM";
  if (score <= 77) return "HIGH";
  return "CRITICAL";
}

function simulateScore(req: RiskScoreRequest): RiskScoreResponse {
  const cid = req.customer_id || req.transaction_id;
  const prevCust = _demoCustCounts.get(cid) ?? 0;
  const devUsers = req.device_fingerprint ? (_demoDeviceUsers.get(req.device_fingerprint)?.size ?? 0) : 0;
  const ipUsers = req.customer_ip ? (_demoIpUsers.get(req.customer_ip)?.size ?? 0) : 0;

  if (req.commit_to_feature_store) {
    _demoCustCounts.set(cid, prevCust + 1);
    if (req.device_fingerprint) {
      const s = _demoDeviceUsers.get(req.device_fingerprint) ?? new Set<string>();
      s.add(cid);
      _demoDeviceUsers.set(req.device_fingerprint, s);
    }
    if (req.customer_ip) {
      const s = _demoIpUsers.get(req.customer_ip) ?? new Set<string>();
      s.add(cid);
      _demoIpUsers.set(req.customer_ip, s);
    }
  }

  let logit = -3.45;
  const factors: Array<{ impact: number; label: string }> = [];
  if (req.payment_method.toUpperCase() === "COD") {
    const highCat = ["electronics", "mobile_phones", "fashion_clothing", "jewellery"].includes(req.product_category);
    const val = (req.order_amount > 10000 ? 0.99 : 0.45) + (highCat ? 0.25 : 0.0);
    logit += val;
    factors.push({ impact: val, label: `[+${val.toFixed(2)} log-odds] High-value COD exposure (Active)` });
  }
  if (req.delivery_pincode_tier.includes("3")) {
    logit += 0.22;
    factors.push({ impact: 0.22, label: "[+0.22 log-odds] Tier-3 delivery pincode (Active)" });
  }
  if (req.customer_return_rate > 0.15) {
    const r = (req.customer_return_rate - 0.1) * 3.1;
    logit += r;
    factors.push({ impact: r, label: `[+${r.toFixed(2)} log-odds] Historical customer return rate (${(req.customer_return_rate * 100).toFixed(1)}%)` });
  }
  if (req.customer_dispute_count > 0) {
    const d = Math.min(2.2, req.customer_dispute_count * 0.65);
    logit += d;
    factors.push({ impact: d, label: `[+${d.toFixed(2)} log-odds] Prior dispute history (${req.customer_dispute_count} disputes)` });
  }
  if (devUsers >= 1) {
    const u = Math.min(2.4, devUsers * 0.85);
    logit += u;
    factors.push({ impact: u, label: `[+${u.toFixed(2)} log-odds] Shared device entity ring (${devUsers} prior users)` });
  }
  if (ipUsers >= 1) {
    const ipw = Math.min(1.8, ipUsers * 0.55);
    logit += ipw;
    factors.push({ impact: ipw, label: `[+${ipw.toFixed(2)} log-odds] Shared IP address ring (${ipUsers} prior users)` });
  }
  if (req.customer_account_age_days < 21 && req.order_amount > 5000) {
    logit += 0.95;
    factors.push({ impact: 0.95, label: `[+0.95 log-odds] New account high-value order (${req.customer_account_age_days}d age)` });
  }

  const calibProb = Number((1 / (1 + Math.exp(-logit))).toFixed(4));
  let score = Math.max(0, Math.min(100, Math.round(calibProb * 100)));
  const inGrayZone = req.enable_llm_review && calibProb >= 0.25 && calibProb <= 0.7;
  if (inGrayZone) {
    score = Math.min(100, Math.round(score * 0.8 + Math.min(82, score + 38) * 0.2));
  }
  const band = determineBand(score);
  const actions: Record<RiskBand, string> = {
    LOW: "Fulfill normally. No additional verification needed.",
    MEDIUM: "Flag for monitoring. Add delivery confirmation with photo proof.",
    HIGH: "Force prepaid payment. Disable COD. Request additional KYC if new customer.",
    CRITICAL: "Reject COD. Alert merchant immediately. Escalate to risk team for manual review.",
  };
  factors.sort((a, b) => b.impact - a.impact);

  return {
    transaction_id: req.transaction_id,
    risk_score: score,
    calibrated_probability: Number((score / 100).toFixed(4)),
    risk_band: band,
    top_reasons: factors.slice(0, 3).map((f) => f.label).length
      ? factors.slice(0, 3).map((f) => f.label)
      : ["[-1.12 log-odds] Prepaid repeat customer low baseline risk (Active)"],
    recommended_action: actions[band],
    false_positive_cost: `₹${Math.round(1200 * Math.max(0.05, 1 - calibProb))} (expected margin at risk if false positive)`,
    inference_time_ms: inGrayZone ? 420.5 : 2.6,
    model_used: inGrayZone ? "demo-sandbox + simulated-llm-cascade" : "demo-sandbox-ml",
    cascade_stage: inGrayZone ? "stage2_llm_grayzone" : "stage1_ml",
    llm_invoked: inGrayZone,
    causal_signals: {
      tx_count_1h: prevCust,
      tx_count_24h: prevCust,
      amt_ratio_to_user_avg: 1.0,
      device_distinct_users_all: devUsers,
      ip_distinct_users_all: ipUsers,
    },
    scored_at: new Date().toISOString(),
  };
}

function simulateDispute(req: ChargebackRequest): ChargebackResponse {
  const isAuth = req.reason_code === "4837" || req.reason_code === "RuPay-001";
  const evidence = isAuth
    ? [
        { evidence_type: "ip_address_log", status: req.customer_ip ? "found" : "missing", detail: req.customer_ip ? `Customer IP: ${req.customer_ip}` : "No IP log available" },
        { evidence_type: "device_fingerprint", status: req.device_fingerprint ? "found" : "missing", detail: req.device_fingerprint ? `Device: ${req.device_fingerprint}` : "No device fingerprint" },
        { evidence_type: "otp_2fa_records", status: req.delivery_otp_verified ? "found" : "missing", detail: req.delivery_otp_verified ? "2FA/OTP verification on record" : "No 2FA records" },
        { evidence_type: "customer_login_history", status: req.customer_login_post_delivery ? "found" : "missing", detail: req.customer_login_post_delivery ? "Customer logged in after delivery" : "No post-delivery login detected" },
      ]
    : [
        { evidence_type: "shipping_tracking", status: req.delivery_tracking_id ? "found" : "missing", detail: req.delivery_tracking_id ? `Tracking ID: ${req.delivery_tracking_id}` : "No tracking ID available" },
        { evidence_type: "delivery_confirmation", status: req.delivery_confirmed ? "found" : "missing", detail: req.delivery_confirmed ? "Delivery confirmed by carrier" : "Delivery not confirmed" },
        { evidence_type: "delivery_signature_or_otp", status: req.delivery_otp_verified ? "found" : "missing", detail: req.delivery_otp_verified ? "OTP-verified delivery" : "No OTP verification record" },
        { evidence_type: "carrier_confirmation", status: req.delivery_tracking_id && req.delivery_confirmed ? "found" : "missing", detail: req.delivery_tracking_id && req.delivery_confirmed ? `Carrier confirmed via ${req.delivery_tracking_id}` : "No carrier confirmation" },
        { evidence_type: "customer_communication", status: "missing", detail: "No communication records" },
      ];

  const found = evidence.filter((e) => e.status === "found").length;
  const completeness = Number((found / evidence.length).toFixed(2));
  const winProb = Math.min(0.95, Math.max(0.1, Number((completeness * 0.7 + (req.delivery_otp_verified ? 0.15 : 0)).toFixed(2))));

  const letterLines = [
    "================================================================",
    "CHARGEBACK DISPUTE RESPONSE LETTER (SANDBOX GROUNDED TEMPLATE)",
    "================================================================",
    "",
    `Merchant:    ${req.merchant_name}`,
    `Order ID:    ${req.order_id}`,
    `Reason Code: ${req.reason_code}`,
    `Amount:      Rs.${(req.order_amount ?? 0).toLocaleString("en-IN", { minimumFractionDigits: 2 })}`,
    ...(req.delivery_tracking_id ? [`Tracking ID: ${req.delivery_tracking_id}`] : []),
    "",
    "EVIDENCE SUPPORTING OUR POSITION:",
    ...evidence.filter((e) => e.status === "found").map((e) => `  [OK] ${e.evidence_type}: ${e.detail}`),
    "",
    "MISSING EVIDENCE:",
    ...(evidence.filter((e) => e.status === "missing").map((e) => `  [--] ${e.evidence_type}: ${e.detail}`)),
    "",
    "Sincerely,",
    `${req.merchant_name} Dispute Resolution Team`,
  ];

  return {
    transaction_id: req.transaction_id,
    order_id: req.order_id,
    reason_code: req.reason_code,
    reason_description: isAuth ? "Unauthorized Transaction" : "Cardholder Dispute — Merchandise Not Received",
    network: req.reason_code.startsWith("RuPay") ? "RuPay" : "Visa",
    filing_deadline: "2027-04-07",
    days_remaining: req.reason_code.startsWith("RuPay") ? 30 : 120,
    win_probability: winProb,
    evidence_items: evidence,
    evidence_completeness: completeness,
    dispute_letter: letterLines.join("\n"),
    ops_time_saved_minutes: 18.7,
    generation_time_seconds: 0.012,
    model_used: "demo-sandbox-grounded-template",
    groundedness_passed: true,
    hallucination_flags: [],
    evidence_citation_rate: 1.0,
    circuit_state: "CLOSED",
  };
}

function getSampleTransactions(params: { risk_band?: string; category?: string }): TransactionRecord[] {
  const sample: TransactionRecord[] = [
    { id: "TXN-DEMO-8812", merchant_id: "Nova Electronics", customer_id: "CUST-3910", order_amount: 34200, product_category: "electronics", payment_method: "COD", city_tier: "Tier3", created_at: "2026-12-08T09:14:22Z", is_fraud: true, risk_score: 84, risk_band: "CRITICAL" },
    { id: "TXN-DEMO-8811", merchant_id: "Kroma Mobiles", customer_id: "CUST-1102", order_amount: 18999, product_category: "mobile_phones", payment_method: "COD", city_tier: "Tier3", created_at: "2026-12-08T09:11:05Z", is_fraud: true, risk_score: 71, risk_band: "HIGH" },
    { id: "TXN-DEMO-8810", merchant_id: "UrbanThread Co", customer_id: "CUST-5821", order_amount: 4250, product_category: "fashion_clothing", payment_method: "COD", city_tier: "Tier2", created_at: "2026-12-08T09:04:41Z", is_fraud: false, risk_score: 39, risk_band: "MEDIUM" },
    { id: "TXN-DEMO-8809", merchant_id: "BookHaven Store", customer_id: "CUST-2009", order_amount: 640, product_category: "books", payment_method: "UPI", city_tier: "Tier1", created_at: "2026-12-08T08:58:19Z", is_fraud: false, risk_score: 4, risk_band: "LOW" },
    { id: "TXN-DEMO-8808", merchant_id: "Aurelia Jewels", customer_id: "CUST-7741", order_amount: 42000, product_category: "jewellery", payment_method: "credit_card", city_tier: "Tier1", created_at: "2026-12-08T08:45:02Z", is_fraud: false, risk_score: 18, risk_band: "LOW" },
    { id: "TXN-DEMO-8807", merchant_id: "Apex Electronics", customer_id: "CUST-9991", order_amount: 21500, product_category: "electronics", payment_method: "COD", city_tier: "Tier3", created_at: "2026-12-08T08:31:50Z", is_fraud: true, risk_score: 52, risk_band: "MEDIUM" },
  ];
  return sample.filter((r) => {
    if (params.risk_band && r.risk_band !== params.risk_band) return false;
    if (params.category && r.product_category !== params.category) return false;
    return true;
  });
}

function getOfflineCheckoutMetrics(threshold: number): EvaluationMetrics {
  const b = (benchmarkData as BenchmarkSummary).benchmarks.checkout_25k;
  const ens = b.ablation[b.ablation.length - 1];
  const tier =
    threshold >= 70
      ? b.policy_tiers["auto_block_0.5pct_fpr"]
      : threshold >= 50
      ? b.policy_tiers["step_up_1.5pct_fpr"]
      : b.policy_tiers["review_5pct_fpr"];

  return {
    total_test_samples: tier.samples,
    fraud_samples: tier.fraud_count,
    legit_samples: tier.samples - tier.fraud_count,
    true_positives: tier.true_positives,
    false_positives: tier.false_positives,
    true_negatives: tier.true_negatives,
    false_negatives: tier.false_negatives,
    precision: tier.precision,
    recall: tier.recall,
    f1_score: tier.f1_score,
    auroc: ens.auroc,
    pr_auc: ens.pr_auc,
    brier_score: ens.brier_score,
    false_positive_rate: tier.false_positive_rate,
    fp_cost_inr: tier.fp_cost,
    tp_savings_inr: tier.tp_savings,
    fn_loss_inr: tier.fn_loss,
    net_impact_inr: tier.net_impact,
    avg_inference_time_ms: 2.8,
    p50_inference_time_ms: 2.6,
    p95_inference_time_ms: 6.1,
    p99_inference_time_ms: 9.8,
    threshold_used: tier.threshold_pct,
  };
}
