import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Cpu, Layers, ShieldCheck, TrendingUp } from "lucide-react";
import { fetchBenchmarks } from "../lib/api";
import type { AblationEntry, BenchmarkSummary } from "../types";

type MetricKey = "pr_auc" | "auroc" | "recall_at_1pct_fpr" | "brier_score" | "net_impact";

const METRIC_LABELS: Record<MetricKey, { label: string; subtitle: string; lowerIsBetter?: boolean }> = {
  pr_auc: { label: "PR-AUC (Imbalanced Primary)", subtitle: "Precision-Recall area on unseen future split" },
  auroc: { label: "AUROC", subtitle: "Rank discrimination across all thresholds" },
  recall_at_1pct_fpr: { label: "Recall @ 1% FPR", subtitle: "Fraud captured at <= 1% legitimate friction" },
  brier_score: { label: "Brier Score (Platt)", subtitle: "Probability calibration error (lower is better)", lowerIsBetter: true },
  net_impact: { label: "Net Financial Impact", subtitle: "Recovered fraud savings minus FP margin cost" },
};

const POLICY_LABELS: Record<string, { title: string; target: string }> = {
  auto_block_0_5pct: { title: "Auto-Block Tier", target: "<= 0.5% FPR" },
  "auto_block_0.5pct_fpr": { title: "Auto-Block Tier", target: "<= 0.5% FPR" },
  "step_up_1.5pct_fpr": { title: "Step-Up Verification", target: "~1.5% FPR" },
  "review_5pct_fpr": { title: "Gray-Zone Review", target: "<= 5.0% FPR" },
};

function formatCurrencyVal(val: number, currency: string): string {
  const prefix = currency === "INR" ? "₹" : currency === "EUR" ? "€" : "$";
  return `${prefix}${val.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}

export function BenchmarksView() {
  const [summary, setSummary] = useState<BenchmarkSummary | null>(null);
  const [selectedKey, setSelectedKey] = useState<string>("ieee_cis_590k");
  const [metricKey, setMetricKey] = useState<MetricKey>("pr_auc");

  useEffect(() => {
    void fetchBenchmarks().then((data) => {
      setSummary(data);
      const keys = Object.keys(data.benchmarks);
      if (keys.length && !keys.includes(selectedKey)) {
        setSelectedKey(keys[0]);
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!summary) {
    return (
      <div className="card-surface rounded-xl p-8 text-center text-xs text-[var(--text-secondary)]">
        Loading Out-Of-Time ML benchmarks...
      </div>
    );
  }

  const datasetKeys = Object.keys(summary.benchmarks);
  const bench = summary.benchmarks[selectedKey] || summary.benchmarks[datasetKeys[0]];
  const ens: AblationEntry | undefined =
    bench.ablation.find((a) => a.model_name === "Calibrated Ensemble") ??
    bench.ablation[bench.ablation.length - 1];
  const rules = bench.ablation[0];

  const totalSamples =
    bench.split_sizes.train +
    bench.split_sizes.val_early +
    bench.split_sizes.val_calib +
    bench.split_sizes.test_oot;

  const maxMetricVal = Math.max(
    ...bench.ablation.map((row) => Math.max(0.0001, row[metricKey])),
    0.0001
  );
  const maxGain = Math.max(...bench.top_features_by_gain.map((f) => f.gain), 1);

  return (
    <div className="space-y-4">
      {/* Dataset Switcher & Zero-Leakage Tag */}
      <div className="card-surface flex flex-wrap items-center justify-between gap-3 rounded-xl p-3.5">
        <div className="flex flex-wrap items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
          {datasetKeys.map((key) => {
            const active = selectedKey === key;
            const item = summary.benchmarks[key];
            return (
              <button
                key={key}
                type="button"
                onClick={() => setSelectedKey(key)}
                className={`relative rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? "text-[var(--text-primary)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="bench-dataset-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 34 }}
                    className="absolute inset-0 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xs"
                  />
                )}
                <span className="relative z-10">{item.dataset}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 font-mono-tabular text-[11px]">
          <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--ok-border)] bg-[var(--ok-soft)] px-2.5 py-1 text-[var(--ok)]">
            <ShieldCheck className="h-3.5 w-3.5" />
            Strict 4-Way OOT Split · Zero Future Leakage
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[var(--text-secondary)]">
            <Cpu className="h-3.5 w-3.5" />
            {bench.device_used.toUpperCase()} ({bench.xgb_train_sec}s XGB)
          </span>
        </div>
      </div>

      {/* 4 Headline OOT Metrics */}
      {ens && (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="card-surface rounded-xl p-4">
            <div className="text-[11px] font-medium text-[var(--text-muted)]">Ensemble AUROC (OOT)</div>
            <div className="mt-1 font-mono-tabular text-2xl font-bold text-[var(--text-primary)]">
              {ens.auroc.toFixed(4)}
            </div>
            <div className="mt-1 font-mono-tabular text-[11px] text-[var(--ok)]">
              {rules ? `+${(ens.auroc - rules.auroc).toFixed(4)} vs Heuristic Rules` : ""}
            </div>
          </div>

          <div className="card-surface rounded-xl p-4">
            <div className="text-[11px] font-medium text-[var(--text-muted)]">PR-AUC (Imbalanced)</div>
            <div className="mt-1 font-mono-tabular text-2xl font-bold text-[var(--text-primary)]">
              {ens.pr_auc.toFixed(4)}
            </div>
            <div className="mt-1 font-mono-tabular text-[11px] text-[var(--ok)]">
              {rules && rules.pr_auc > 0 ? `${(ens.pr_auc / rules.pr_auc).toFixed(1)}x lift vs Rules` : ""}
            </div>
          </div>

          <div className="card-surface rounded-xl p-4">
            <div className="text-[11px] font-medium text-[var(--text-muted)]">Brier Score (Platt)</div>
            <div className="mt-1 font-mono-tabular text-2xl font-bold text-[var(--text-primary)]">
              {ens.brier_score.toFixed(5)}
            </div>
            <div className="mt-1 font-mono-tabular text-[11px] text-[var(--text-secondary)]">
              Optimal threshold: {bench.cost_optimal_threshold} / 100
            </div>
          </div>

          <div className="card-surface rounded-xl p-4">
            <div className="text-[11px] font-medium text-[var(--text-muted)]">Recall @ 1% FPR</div>
            <div className="mt-1 font-mono-tabular text-2xl font-bold text-[var(--text-primary)]">
              {(ens.recall_at_1pct_fpr * 100).toFixed(2)}%
            </div>
            <div className="mt-1 font-mono-tabular text-[11px] text-[var(--text-secondary)]">
              Test Fraud Rate: {(ens.fraud_rate * 100).toFixed(2)}%
            </div>
          </div>
        </div>
      )}

      {/* Chronological Split Timeline */}
      <div className="card-surface rounded-xl p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-[var(--text-secondary)]" />
            <span className="text-xs font-semibold text-[var(--text-primary)]">
              Chronological Out-Of-Time Validation Protocol ({totalSamples.toLocaleString()} txns)
            </span>
          </div>
          <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
            XGB Weight {bench.blend_weight_xgb} · LGB Weight {(1 - bench.blend_weight_xgb).toFixed(2)}
          </span>
        </div>

        <div className="flex h-3 w-full overflow-hidden rounded-full border border-[var(--border-hairline)]">
          <div
            style={{ width: `${(bench.split_sizes.train / totalSamples) * 100}%` }}
            className="bg-[var(--text-primary)]"
            title={`Train: ${bench.split_sizes.train.toLocaleString()}`}
          />
          <div
            style={{ width: `${(bench.split_sizes.val_early / totalSamples) * 100}%` }}
            className="bg-[var(--accent)]"
            title={`Early Stop Val: ${bench.split_sizes.val_early.toLocaleString()}`}
          />
          <div
            style={{ width: `${(bench.split_sizes.val_calib / totalSamples) * 100}%` }}
            className="bg-[var(--warn)]"
            title={`Platt Calib Val: ${bench.split_sizes.val_calib.toLocaleString()}`}
          />
          <div
            style={{ width: `${(bench.split_sizes.test_oot / totalSamples) * 100}%` }}
            className="bg-[var(--ok)]"
            title={`Unseen OOT Test: ${bench.split_sizes.test_oot.toLocaleString()}`}
          />
        </div>

        <div className="mt-2.5 grid grid-cols-2 gap-2 font-mono-tabular text-[11px] sm:grid-cols-4">
          <div className="flex items-center gap-2 text-[var(--text-secondary)]">
            <span className="h-2 w-2 rounded-full bg-[var(--text-primary)]" />
            Train: {bench.split_sizes.train.toLocaleString()}
          </div>
          <div className="flex items-center gap-2 text-[var(--text-secondary)]">
            <span className="h-2 w-2 rounded-full bg-[var(--accent)]" />
            Early-Stop: {bench.split_sizes.val_early.toLocaleString()}
          </div>
          <div className="flex items-center gap-2 text-[var(--text-secondary)]">
            <span className="h-2 w-2 rounded-full bg-[var(--warn)]" />
            Calibration: {bench.split_sizes.val_calib.toLocaleString()}
          </div>
          <div className="flex items-center gap-2 text-[var(--text-secondary)]">
            <span className="h-2 w-2 rounded-full bg-[var(--ok)]" />
            Future OOT Test: {bench.split_sizes.test_oot.toLocaleString()}
          </div>
        </div>
      </div>

      {/* Main Chart + Feature Gains */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Ablation Comparison Chart & Table */}
        <div className="card-surface rounded-xl p-5 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] pb-3">
            <div>
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                5-Model Out-of-Time Ablation Ladder
              </h3>
              <p className="text-[11px] text-[var(--text-secondary)]">
                {METRIC_LABELS[metricKey].subtitle}
              </p>
            </div>
            <div className="flex flex-wrap gap-1">
              {(Object.keys(METRIC_LABELS) as MetricKey[]).map((mk) => (
                <button
                  key={mk}
                  type="button"
                  onClick={() => setMetricKey(mk)}
                  className={`rounded-md border px-2 py-1 font-mono-tabular text-[11px] transition-colors ${
                    metricKey === mk
                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)] font-semibold text-[var(--accent)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {mk === "recall_at_1pct_fpr"
                    ? "Rec@1%"
                    : mk === "brier_score"
                    ? "Brier"
                    : mk === "net_impact"
                    ? "Savings"
                    : mk.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            {bench.ablation.map((row, idx) => {
              const rawVal = row[metricKey];
              const pct = Math.max(4, Math.min(100, (rawVal / maxMetricVal) * 100));
              const isEnsemble = row.model_name === "Calibrated Ensemble";
              const display =
                metricKey === "net_impact"
                  ? formatCurrencyVal(rawVal, row.currency)
                  : metricKey === "recall_at_1pct_fpr"
                  ? `${(rawVal * 100).toFixed(2)}%`
                  : rawVal.toFixed(metricKey === "brier_score" ? 5 : 4);

              return (
                <div key={row.model_name} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className={isEnsemble ? "font-semibold text-[var(--text-primary)]" : "text-[var(--text-secondary)]"}>
                      {row.model_name}
                    </span>
                    <span className="font-mono-tabular font-semibold text-[var(--text-primary)]">
                      {display}
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                    <motion.div
                      key={`${selectedKey}-${metricKey}-${row.model_name}`}
                      initial={{ width: 0 }}
                      animate={{ width: `${pct}%` }}
                      transition={{ duration: 0.4, delay: idx * 0.04 }}
                      className={`h-full rounded-full ${
                        isEnsemble
                          ? "bg-[var(--accent)]"
                          : row.model_name.startsWith("XGB") || row.model_name === "LightGBM"
                          ? "bg-[var(--text-primary)]"
                          : "bg-[var(--text-muted)]/60"
                      }`}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Operating Policy Tiers */}
          <div className="mt-6 border-t border-[var(--border-hairline)] pt-4">
            <div className="mb-2.5 flex items-center gap-2">
              <TrendingUp className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Calibrated Operating Policy Tiers (Calibrated Ensemble)
              </h4>
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
              {Object.entries(bench.policy_tiers).map(([tierKey, tier]) => {
                const meta = POLICY_LABELS[tierKey] ?? { title: tierKey, target: "" };
                return (
                  <div
                    key={tierKey}
                    className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-3"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-[var(--text-primary)]">
                        {meta.title}
                      </span>
                      <span className="font-mono-tabular text-[10px] text-[var(--text-muted)]">
                        &ge; {tier.threshold_pct}
                      </span>
                    </div>
                    <div className="mt-2 space-y-1 font-mono-tabular text-[11px]">
                      <div className="flex justify-between">
                        <span className="text-[var(--text-secondary)]">Precision</span>
                        <span className="font-semibold text-[var(--text-primary)]">
                          {(tier.precision * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[var(--text-secondary)]">Recall</span>
                        <span className="text-[var(--text-primary)]">
                          {(tier.recall * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[var(--text-secondary)]">Actual FPR</span>
                        <span className="text-[var(--ok)]">
                          {(tier.false_positive_rate * 100).toFixed(2)}%
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Top XGBoost Gain Features */}
        <div className="card-surface rounded-xl p-5 lg:col-span-5">
          <div className="mb-4 border-b border-[var(--border-hairline)] pb-3">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Top Features by XGBoost Split Gain
            </h3>
            <p className="text-[11px] text-[var(--text-secondary)]">
              Purely causal / in-time features (zero leaked target aggregates)
            </p>
          </div>

          <div className="space-y-2.5">
            {bench.top_features_by_gain.slice(0, 10).map((feat, idx) => (
              <div key={feat.feature} className="space-y-1">
                <div className="flex items-center justify-between font-mono-tabular text-xs">
                  <span className="truncate text-[var(--text-primary)]">{feat.feature}</span>
                  <span className="text-[var(--text-secondary)]">{feat.gain.toFixed(1)}</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                  <motion.div
                    key={`${selectedKey}-feat-${feat.feature}`}
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.max(5, (feat.gain / maxGain) * 100)}%` }}
                    transition={{ duration: 0.35, delay: idx * 0.03 }}
                    className="h-full rounded-full bg-[var(--text-primary)]/80"
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
