export type RiskBand = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";

export type CircuitState = "CLOSED" | "OPEN" | "HALF_OPEN";

export interface CircuitBreakerSnapshot {
  state: CircuitState | string;
  failure_count: number;
  fail_threshold: number;
  cooldown_sec: number;
  total_requests: number;
  total_fallbacks: number;
  last_error: string | null;
}

export interface HealthResponse {
  status: string;
  service: string;
  ml_model_loaded: boolean;
  ml_model_version: string;
  feature_store_events: number;
  llm_circuit_breaker: CircuitBreakerSnapshot;
}

export interface RiskScoreRequest {
  transaction_id: string;
  customer_id?: string | null;
  merchant_id?: string | null;
  order_amount: number;
  product_category: string;
  payment_method: string;
  customer_return_rate: number;
  customer_dispute_count: number;
  customer_account_age_days: number;
  orders_last_30_days?: number | null;
  first_order?: boolean | null;
  delivery_pincode_tier: string;
  time_of_day: string;
  basket_has_multiple_high_value: boolean;
  discount_percentage: number;
  device_fingerprint?: string | null;
  customer_ip?: string | null;
  email_domain?: string | null;
  timestamp_sec?: number | null;
  enable_llm_review: boolean;
  commit_to_feature_store: boolean;
}

export interface CausalSignals {
  tx_count_1h?: number;
  tx_count_24h?: number;
  amt_ratio_to_user_avg?: number;
  device_distinct_users_all?: number;
  ip_distinct_users_all?: number;
}

export interface RiskScoreResponse {
  transaction_id: string;
  risk_score: number;
  calibrated_probability: number;
  risk_band: RiskBand;
  top_reasons: string[];
  recommended_action: string;
  false_positive_cost: string;
  inference_time_ms: number;
  model_used: string;
  cascade_stage: string;
  llm_invoked: boolean;
  causal_signals: CausalSignals;
  scored_at: string;
}

export interface ChargebackRequest {
  transaction_id: string;
  order_id: string;
  reason_code: string;
  merchant_name: string;
  chargeback_filed_date?: string | null;
  order_amount?: number | null;
  product_category?: string | null;
  payment_method?: string | null;
  customer_email_hash?: string | null;
  delivery_tracking_id?: string | null;
  delivery_confirmed?: boolean | null;
  delivery_date?: string | null;
  delivery_otp_verified?: boolean | null;
  customer_ip?: string | null;
  device_fingerprint?: string | null;
  customer_login_post_delivery?: boolean | null;
  return_requested?: boolean | null;
}

export interface EvidenceItem {
  evidence_type: string;
  status: "found" | "missing" | "partial" | string;
  detail: string;
}

export interface ChargebackResponse {
  transaction_id: string;
  order_id: string;
  reason_code: string;
  reason_description: string;
  network: string;
  filing_deadline: string;
  days_remaining: number;
  win_probability: number;
  evidence_items: EvidenceItem[];
  evidence_completeness: number;
  dispute_letter: string;
  ops_time_saved_minutes: number;
  generation_time_seconds: number;
  model_used: string;
  groundedness_passed: boolean;
  hallucination_flags: string[];
  evidence_citation_rate: number;
  circuit_state: string;
}

export interface TransactionRecord {
  id: string;
  merchant_id: string;
  customer_id: string;
  order_amount: number;
  product_category: string;
  payment_method: string;
  city_tier: string;
  created_at: string;
  is_fraud: boolean | null;
  risk_score: number | null;
  risk_band: string | null;
}

export interface EvaluationMetrics {
  total_test_samples: number;
  fraud_samples: number;
  legit_samples: number;
  true_positives: number;
  false_positives: number;
  true_negatives: number;
  false_negatives: number;
  precision: number;
  recall: number;
  f1_score: number;
  auroc: number | null;
  pr_auc: number | null;
  brier_score: number | null;
  false_positive_rate: number;
  fp_cost_inr: number;
  tp_savings_inr: number;
  fn_loss_inr: number;
  net_impact_inr: number;
  avg_inference_time_ms: number;
  p50_inference_time_ms: number;
  p95_inference_time_ms: number;
  p99_inference_time_ms: number;
  threshold_used: number;
}

export interface ChargebackMetrics {
  total_disputes_processed: number;
  avg_evidence_completeness: number;
  avg_win_probability: number;
  avg_generation_time_seconds: number;
  groundedness_pass_rate: number;
  avg_evidence_citation_rate: number;
  avg_ops_time_saved_minutes: number;
}

export interface AblationEntry {
  model_name: string;
  samples: number;
  fraud_count: number;
  fraud_rate: number;
  auroc: number;
  pr_auc: number;
  brier_score: number;
  recall_at_1pct_fpr: number;
  recall_at_5pct_fpr: number;
  threshold_pct: number;
  precision: number;
  recall: number;
  f1_score: number;
  false_positive_rate: number;
  true_positives: number;
  false_positives: number;
  true_negatives: number;
  false_negatives: number;
  fp_cost: number;
  tp_savings: number;
  fn_loss: number;
  net_impact: number;
  currency: string;
  inference_ms_total: number;
}

export interface DatasetBenchmark {
  dataset: string;
  device_used: string;
  xgb_best_iteration: number;
  xgb_train_sec: number;
  lgb_train_sec: number;
  blend_weight_xgb: number;
  cost_optimal_threshold: number;
  val_calib_expected_value: number;
  split_sizes: {
    train: number;
    val_early: number;
    val_calib: number;
    test_oot: number;
  };
  top_features_by_gain: Array<{ feature: string; gain: number }>;
  ablation: AblationEntry[];
  policy_tiers: Record<string, AblationEntry>;
}

export interface BenchmarkSummary {
  generated_at: string;
  benchmarks: Record<string, DatasetBenchmark>;
}
