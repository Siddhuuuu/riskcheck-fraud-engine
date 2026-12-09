import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  ArrowUpRight,
  Database,
  Play,
  RefreshCw,
  Search,
  ShieldCheck,
  X,
} from "lucide-react";
import { PRODUCT_CATEGORIES } from "../data/presets";
import { fetchChargebackMetrics, fetchMetrics, fetchTransactions, runLiveEvaluation } from "../lib/api";
import type { ChargebackMetrics, EvaluationMetrics, RiskScoreRequest, TransactionRecord } from "../types";

interface TransactionsTelemetryViewProps {
  demoSandbox: boolean;
  onReplayTransaction: (req: RiskScoreRequest) => void;
}

export function TransactionsTelemetryView({
  demoSandbox,
  onReplayTransaction,
}: TransactionsTelemetryViewProps) {
  const [rows, setRows] = useState<TransactionRecord[]>([]);
  const [source, setSource] = useState<"live" | "sandbox">("live");
  const [loadingRows, setLoadingRows] = useState(false);

  const [riskBandFilter, setRiskBandFilter] = useState<string>("");
  const [catFilter, setCatFilter] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState<string>("");

  const [selectedRow, setSelectedRow] = useState<TransactionRecord | null>(null);

  const [threshold, setThreshold] = useState<number>(37);
  const [evalMetrics, setEvalMetrics] = useState<EvaluationMetrics | null>(null);
  const [cbMetrics, setCbMetrics] = useState<ChargebackMetrics | null>(null);
  const [evaluating, setEvaluating] = useState(false);

  async function loadTransactions() {
    setLoadingRows(true);
    try {
      const { data, source: src } = await fetchTransactions({
        limit: 80,
        risk_band: riskBandFilter || undefined,
        category: catFilter || undefined,
      });
      setRows(data);
      setSource(src);
    } finally {
      setLoadingRows(false);
    }
  }

  async function loadEvalTelemetry(t: number) {
    const [mRes, cbRes] = await Promise.all([fetchMetrics(t), fetchChargebackMetrics()]);
    if (mRes.data) setEvalMetrics(mRes.data);
    setCbMetrics(cbRes);
  }

  useEffect(() => {
    void loadTransactions();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [riskBandFilter, catFilter]);

  useEffect(() => {
    void loadEvalTelemetry(threshold);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threshold]);

  async function handleRunEvaluation() {
    if (demoSandbox) {
      await loadEvalTelemetry(threshold);
      return;
    }
    setEvaluating(true);
    try {
      const fresh = await runLiveEvaluation(threshold);
      setEvalMetrics(fresh);
      await loadTransactions();
    } catch {
      await loadEvalTelemetry(threshold);
    } finally {
      setEvaluating(false);
    }
  }

  const visibleRows = rows.filter((r) => {
    if (!searchQuery.trim()) return true;
    const q = searchQuery.toLowerCase();
    return (
      r.id.toLowerCase().includes(q) ||
      r.merchant_id.toLowerCase().includes(q) ||
      r.customer_id.toLowerCase().includes(q) ||
      r.product_category.toLowerCase().includes(q)
    );
  });

  function badgeClass(band: string | null) {
    switch (band) {
      case "LOW":
        return "border-[var(--ok-border)] bg-[var(--ok-soft)] text-[var(--ok)]";
      case "MEDIUM":
        return "border-[var(--warn-border)] bg-[var(--warn-soft)] text-[var(--warn)]";
      case "HIGH":
        return "border-[var(--high-border)] bg-[var(--high-soft)] text-[var(--high)]";
      case "CRITICAL":
        return "border-[var(--crit-border)] bg-[var(--crit-soft)] text-[var(--crit)]";
      default:
        return "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-muted)]";
    }
  }

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Left 8 Cols: Single-JOIN Transaction Ledger */}
      <div className="card-surface overflow-hidden rounded-xl lg:col-span-8">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] p-4">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-[var(--text-secondary)]" />
            <div>
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                Checkout Ledger (Single-JOIN Zero N+1 Query)
              </h2>
              <p className="text-[11px] text-[var(--text-secondary)]">
                Click any row to inspect or replay through Stage 1/2 Risk Scorer
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-tabular text-[10px] text-[var(--text-muted)]">
              {source === "live" ? "SQLITE WAL LIVE" : "SAMPLE LEDGER"}
            </span>
            <button
              type="button"
              onClick={() => void loadTransactions()}
              className="flex h-7 w-7 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingRows ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {/* Filters */}
        <div className="grid grid-cols-1 gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)]/40 p-3 sm:grid-cols-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search ID, merchant, customer..."
              className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] py-1.5 pl-8 pr-2.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
            />
          </div>

          <select
            value={riskBandFilter}
            onChange={(e) => setRiskBandFilter(e.target.value)}
            className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
          >
            <option value="">All Risk Bands</option>
            {["LOW", "MEDIUM", "HIGH", "CRITICAL"].map((b) => (
              <option key={b} value={b}>
                {b}
              </option>
            ))}
          </select>

          <select
            value={catFilter}
            onChange={(e) => setCatFilter(e.target.value)}
            className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
          >
            <option value="">All Categories</option>
            {PRODUCT_CATEGORIES.map((c) => (
              <option key={c} value={c}>
                {c.replace(/_/g, " ")}
              </option>
            ))}
          </select>
        </div>

        {/* Table */}
        <div className="max-h-[540px] overflow-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="sticky top-0 z-10 border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              <tr>
                <th className="px-3.5 py-2.5">Transaction</th>
                <th className="px-3.5 py-2.5">Category / Pay</th>
                <th className="px-3.5 py-2.5 text-right">Amount</th>
                <th className="px-3.5 py-2.5 text-right">Score</th>
                <th className="px-3.5 py-2.5">Band</th>
                <th className="px-3.5 py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {visibleRows.map((row) => (
                <tr
                  key={row.id}
                  onClick={() => setSelectedRow(row)}
                  className="cursor-pointer transition-colors hover:bg-[var(--bg-subtle)]/60"
                >
                  <td className="px-3.5 py-2.5">
                    <div className="font-mono-tabular font-medium text-[var(--text-primary)]">
                      {row.id.slice(0, 14)}
                    </div>
                    <div className="text-[11px] text-[var(--text-secondary)]">
                      {row.merchant_id} · {row.city_tier}
                    </div>
                  </td>
                  <td className="px-3.5 py-2.5">
                    <div className="text-[var(--text-primary)]">
                      {row.product_category.replace(/_/g, " ")}
                    </div>
                    <div className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                      {row.payment_method}
                    </div>
                  </td>
                  <td className="px-3.5 py-2.5 text-right font-mono-tabular font-semibold text-[var(--text-primary)]">
                    ₹{row.order_amount.toLocaleString("en-IN", { maximumFractionDigits: 0 })}
                  </td>
                  <td className="px-3.5 py-2.5 text-right font-mono-tabular font-semibold text-[var(--text-primary)]">
                    {row.risk_score !== null ? row.risk_score : "—"}
                  </td>
                  <td className="px-3.5 py-2.5">
                    <span
                      className={`inline-block rounded border px-1.5 py-0.5 font-mono-tabular text-[10px] font-semibold ${badgeClass(
                        row.risk_band
                      )}`}
                    >
                      {row.risk_band ?? "UNSCORED"}
                    </span>
                  </td>
                  <td className="px-3.5 py-2.5 text-right">
                    <span className="inline-flex items-center gap-0.5 text-[11px] font-medium text-[var(--accent)]">
                      Inspect <ArrowUpRight className="h-3 w-3" />
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Right 4 Cols: Threshold Evaluator & Latency Telemetry */}
      <div className="space-y-4 lg:col-span-4">
        <div className="card-surface rounded-xl p-4">
          <div className="mb-3 flex items-center justify-between border-b border-[var(--border-hairline)] pb-2.5">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-[var(--text-secondary)]" />
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                OOT Threshold Evaluator
              </h3>
            </div>
            <span className="font-mono-tabular text-xs font-bold text-[var(--accent)]">
              &ge; {threshold}
            </span>
          </div>

          <div className="space-y-3">
            <input
              type="range"
              min={10}
              max={90}
              step={1}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full accent-[var(--accent)]"
            />
            <button
              type="button"
              disabled={evaluating}
              onClick={() => void handleRunEvaluation()}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--text-primary)] px-3 py-2 text-xs font-semibold text-[var(--bg-surface)] hover:opacity-90 disabled:opacity-50"
            >
              <Play className="h-3 w-3 fill-current" />
              {evaluating ? "Evaluating Test Split..." : "Evaluate OOT Split (POST /api/evaluate)"}
            </button>

            {evalMetrics && (
              <div className="space-y-3 pt-2">
                <div className="grid grid-cols-2 gap-2 font-mono-tabular text-xs">
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">Precision</div>
                    <div className="text-base font-bold text-[var(--text-primary)]">
                      {(evalMetrics.precision * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">Recall</div>
                    <div className="text-base font-bold text-[var(--text-primary)]">
                      {(evalMetrics.recall * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">P50 Latency</div>
                    <div className="text-base font-bold text-[var(--ok)]">
                      {evalMetrics.p50_inference_time_ms.toFixed(2)} ms
                    </div>
                  </div>
                  <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">P99 Latency</div>
                    <div className="text-base font-bold text-[var(--text-primary)]">
                      {evalMetrics.p99_inference_time_ms.toFixed(2)} ms
                    </div>
                  </div>
                </div>

                {/* Confusion Matrix Mini Grid */}
                <div className="grid grid-cols-2 gap-1.5 font-mono-tabular text-[11px]">
                  <div className="rounded border border-[var(--ok-border)] bg-[var(--ok-soft)]/60 p-2">
                    <span className="text-[var(--text-muted)]">TP:</span>{" "}
                    <strong className="text-[var(--ok)]">{evalMetrics.true_positives}</strong>
                  </div>
                  <div className="rounded border border-[var(--warn-border)] bg-[var(--warn-soft)]/60 p-2">
                    <span className="text-[var(--text-muted)]">FP:</span>{" "}
                    <strong className="text-[var(--warn)]">{evalMetrics.false_positives}</strong>
                  </div>
                  <div className="rounded border border-[var(--crit-border)] bg-[var(--crit-soft)]/60 p-2">
                    <span className="text-[var(--text-muted)]">FN:</span>{" "}
                    <strong className="text-[var(--crit)]">{evalMetrics.false_negatives}</strong>
                  </div>
                  <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2">
                    <span className="text-[var(--text-muted)]">TN:</span>{" "}
                    <strong className="text-[var(--text-primary)]">{evalMetrics.true_negatives}</strong>
                  </div>
                </div>

                <div className="rounded-lg border border-[var(--ok-border)] bg-[var(--ok-soft)]/50 p-3 font-mono-tabular">
                  <div className="text-[10px] uppercase text-[var(--text-muted)]">
                    Net Impact (Savings - FP Friction)
                  </div>
                  <div className="mt-0.5 text-lg font-bold text-[var(--ok)]">
                    ₹{evalMetrics.net_impact_inr.toLocaleString("en-IN", { maximumFractionDigits: 0 })}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Chargeback Telemetry */}
        <div className="card-surface rounded-xl p-4">
          <div className="mb-2.5 flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[var(--text-secondary)]" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Measured Chargeback Telemetry
            </h3>
          </div>
          {cbMetrics ? (
            <div className="space-y-1.5 font-mono-tabular text-xs">
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Disputes Processed</span>
                <strong className="text-[var(--text-primary)]">{cbMetrics.total_disputes_processed}</strong>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Groundedness Pass Rate</span>
                <strong className="text-[var(--ok)]">
                  {(cbMetrics.groundedness_pass_rate * 100).toFixed(1)}%
                </strong>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Avg Citation Coverage</span>
                <strong className="text-[var(--text-primary)]">
                  {(cbMetrics.avg_evidence_citation_rate * 100).toFixed(1)}%
                </strong>
              </div>
              <div className="flex justify-between">
                <span className="text-[var(--text-secondary)]">Avg Generation Latency</span>
                <strong className="text-[var(--text-primary)]">
                  {cbMetrics.avg_generation_time_seconds.toFixed(2)}s
                </strong>
              </div>
            </div>
          ) : (
            <p className="text-xs text-[var(--text-secondary)]">
              Run a dispute in Chargeback Defense to populate measured DB telemetry.
            </p>
          )}
        </div>
      </div>

      {/* Slide-Over Detail Drawer */}
      <AnimatePresence>
        {selectedRow && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setSelectedRow(null)}
            className="fixed inset-0 z-50 flex justify-end bg-black/35 backdrop-blur-[1px]"
          >
            <motion.div
              initial={{ x: "100%" }}
              animate={{ x: 0 }}
              exit={{ x: "100%" }}
              transition={{ type: "spring", stiffness: 360, damping: 34 }}
              onClick={(e) => e.stopPropagation()}
              className="h-full w-full max-w-md border-l border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 shadow-2xl"
            >
              <div className="flex items-start justify-between border-b border-[var(--border-hairline)] pb-4">
                <div>
                  <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                    TRANSACTION INSPECTOR
                  </span>
                  <h3 className="mt-1 font-mono-tabular text-sm font-bold text-[var(--text-primary)]">
                    {selectedRow.id}
                  </h3>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedRow(null)}
                  className="rounded-md border border-[var(--border-hairline)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="mt-4 space-y-2.5 font-mono-tabular text-xs">
                {[
                  ["Merchant", selectedRow.merchant_id],
                  ["Customer", selectedRow.customer_id],
                  ["Order Amount", `₹${selectedRow.order_amount.toLocaleString("en-IN")}`],
                  ["Category", selectedRow.product_category],
                  ["Payment Method", selectedRow.payment_method],
                  ["City Tier", selectedRow.city_tier],
                  ["Recorded Score", selectedRow.risk_score !== null ? String(selectedRow.risk_score) : "Not scored"],
                  ["Risk Band", selectedRow.risk_band ?? "N/A"],
                  ["Ground Truth Fraud", selectedRow.is_fraud === null ? "Unknown" : selectedRow.is_fraud ? "FRAUD (1)" : "LEGIT (0)"],
                ].map(([k, v]) => (
                  <div
                    key={k}
                    className="flex items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 px-3 py-2"
                  >
                    <span className="text-[var(--text-muted)]">{k}</span>
                    <span className="font-semibold text-[var(--text-primary)]">{v}</span>
                  </div>
                ))}
              </div>

              <div className="mt-6">
                <button
                  type="button"
                  onClick={() => {
                    onReplayTransaction({
                      transaction_id: `${selectedRow.id}-REPLAY`,
                      customer_id: selectedRow.customer_id,
                      merchant_id: selectedRow.merchant_id,
                      order_amount: selectedRow.order_amount,
                      product_category: selectedRow.product_category,
                      payment_method: selectedRow.payment_method,
                      customer_return_rate: selectedRow.is_fraud ? 0.36 : 0.05,
                      customer_dispute_count: selectedRow.is_fraud ? 1 : 0,
                      customer_account_age_days: selectedRow.is_fraud ? 8 : 365,
                      first_order: Boolean(selectedRow.is_fraud),
                      delivery_pincode_tier: selectedRow.city_tier || "Tier1",
                      time_of_day: selectedRow.is_fraud ? "night" : "afternoon",
                      basket_has_multiple_high_value: selectedRow.order_amount > 15000,
                      discount_percentage: selectedRow.is_fraud ? 35 : 5,
                      enable_llm_review: true,
                      commit_to_feature_store: false,
                    });
                    setSelectedRow(null);
                  }}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--text-primary)] px-4 py-2.5 text-xs font-semibold text-[var(--bg-surface)] hover:opacity-90"
                >
                  <Play className="h-3.5 w-3.5 fill-current" />
                  Replay in Cascade Risk Scorer
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
