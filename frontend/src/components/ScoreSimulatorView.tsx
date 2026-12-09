import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  Check,
  Code2,
  Copy,
  Flame,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  UserPlus,
} from "lucide-react";
import { PAYMENT_METHODS, PRODUCT_CATEGORIES, SCORE_PRESETS } from "../data/presets";
import { scoreTransaction } from "../lib/api";
import type { RiskBand, RiskScoreRequest, RiskScoreResponse } from "../types";
import { CascadePipelineStrip } from "./CascadePipelineStrip";

interface ScoreSimulatorViewProps {
  demoSandbox: boolean;
  healthReady?: boolean;
  externalPayload?: RiskScoreRequest | null;
  onClearExternalPayload?: () => void;
  onOpenDisputeFromTxn?: (req: RiskScoreRequest) => void;
}

const BAND_STYLES: Record<RiskBand, { text: string; bg: string; border: string; bar: string }> = {
  LOW: {
    text: "text-[var(--ok)]",
    bg: "bg-[var(--ok-soft)]",
    border: "border-[var(--ok-border)]",
    bar: "bg-[var(--ok)]",
  },
  MEDIUM: {
    text: "text-[var(--warn)]",
    bg: "bg-[var(--warn-soft)]",
    border: "border-[var(--warn-border)]",
    bar: "bg-[var(--warn)]",
  },
  HIGH: {
    text: "text-[var(--high)]",
    bg: "bg-[var(--high-soft)]",
    border: "border-[var(--high-border)]",
    bar: "bg-[var(--high)]",
  },
  CRITICAL: {
    text: "text-[var(--crit)]",
    bg: "bg-[var(--crit-soft)]",
    border: "border-[var(--crit-border)]",
    bar: "bg-[var(--crit)]",
  },
};

function parseShapReason(reason: string): { logOdds: number | null; text: string } {
  const m = reason.match(/^\[([+-]?\d+(?:\.\d+)?)\s+log-odds\]\s*(.+)$/i);
  if (!m) return { logOdds: null, text: reason };
  return { logOdds: parseFloat(m[1]), text: m[2] };
}

export function ScoreSimulatorView({
  demoSandbox,
  healthReady = true,
  externalPayload,
  onClearExternalPayload,
  onOpenDisputeFromTxn,
}: ScoreSimulatorViewProps) {
  const [selectedPreset, setSelectedPreset] = useState<string>(SCORE_PRESETS[1].id);
  const [form, setForm] = useState<RiskScoreRequest>(SCORE_PRESETS[1].payload);
  const [result, setResult] = useState<RiskScoreResponse | null>(null);
  const [resultSource, setResultSource] = useState<"live" | "sandbox">("live");
  const [loading, setLoading] = useState(false);
  const [ringStep, setRingStep] = useState(1);
  const [showWire, setShowWire] = useState(false);
  const [copiedCurl, setCopiedCurl] = useState(false);
  const [tilt, setTilt] = useState({ rx: 0, ry: 0 });

  async function runScore(payload: RiskScoreRequest) {
    setLoading(true);
    try {
      const { data, source } = await scoreTransaction(payload, demoSandbox);
      setResult(data);
      setResultSource(source);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!healthReady) return;
    if (externalPayload) {
      setSelectedPreset("custom");
      setForm(externalPayload);
      void runScore(externalPayload);
      onClearExternalPayload?.();
    } else if (!result || (resultSource === "sandbox" && !demoSandbox)) {
      void runScore(form);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalPayload, healthReady, demoSandbox]);

  function applyPreset(presetId: string) {
    const preset = SCORE_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setSelectedPreset(preset.id);
    const next = { ...preset.payload };
    setForm(next);
    void runScore(next);
  }

  function handleFireRingMember() {
    const nextStep = ringStep + 1;
    setRingStep(nextStep);
    const ringPayload: RiskScoreRequest = {
      ...form,
      transaction_id: `TXN-RING-${100 + nextStep}`,
      customer_id: `CUST-RING-${400 + nextStep}`,
      device_fingerprint: form.device_fingerprint || "Android-Chrome-Mobile-RING03",
      customer_ip: form.customer_ip || "103.21.244.13",
      commit_to_feature_store: true,
    };
    setForm(ringPayload);
    setSelectedPreset("custom");
    void runScore(ringPayload);
  }

  function copyCurlCommand() {
    const body = JSON.stringify(form).replace(/"/g, '\\"');
    const cmd = `curl -X POST http://127.0.0.1:8000/api/score -H "Content-Type: application/json" -d "${body}"`;
    void navigator.clipboard.writeText(cmd);
    setCopiedCurl(true);
    window.setTimeout(() => setCopiedCurl(false), 1400);
  }

  const band = result?.risk_band ?? "MEDIUM";
  const tone = BAND_STYLES[band];
  const stageMode = !result
    ? "idle"
    : result.llm_invoked || result.cascade_stage.includes("stage2")
    ? "stage2_llm_grayzone"
    : "stage1_ml";

  const curlPreview = `curl -X POST http://127.0.0.1:8000/api/score \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(form, null, 2)}'`;

  return (
    <div className="space-y-4">
      {/* Architecture Flow Strip */}
      <CascadePipelineStrip
        activeStage={stageMode}
        latencyMs={result?.inference_time_ms}
        llmInvoked={result?.llm_invoked}
        calibratedProb={result?.calibrated_probability}
      />

      {/* Preset Bar */}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {SCORE_PRESETS.map((preset) => {
          const active = selectedPreset === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset.id)}
              className={`group flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${
                active
                  ? "border-[var(--accent)] bg-[var(--bg-surface)] ring-1 ring-[var(--accent)]/20 shadow-sm"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[var(--text-primary)]">
                  {preset.label}
                </span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono-tabular text-[10px] font-medium ${
                    active
                      ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "bg-[var(--bg-subtle)] text-[var(--text-muted)]"
                  }`}
                >
                  {preset.tag}
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-snug text-[var(--text-secondary)]">
                {preset.subtitle}
              </p>
            </button>
          );
        })}
      </div>

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Request Builder */}
        <div className="card-surface rounded-xl p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between border-b border-[var(--border-hairline)] pb-3">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-[var(--text-secondary)]" />
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                Checkout Event Payload
              </h2>
            </div>
            <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
              POST /api/score
            </span>
          </div>

          <div className="space-y-4">
            {/* Amount & Quick Chips */}
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label className="text-xs font-medium text-[var(--text-secondary)]">
                  Order Amount (INR)
                </label>
                <span className="font-mono-tabular text-xs font-semibold text-[var(--text-primary)]">
                  ₹{form.order_amount.toLocaleString("en-IN")}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={100}
                  max={250000}
                  step={250}
                  value={form.order_amount}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, order_amount: Math.max(0, Number(e.target.value)) });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 font-mono-tabular text-sm text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
                <div className="flex shrink-0 gap-1">
                  {[850, 4500, 18500, 35000].map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => {
                        setSelectedPreset("custom");
                        setForm({ ...form, order_amount: amt });
                      }}
                      className={`rounded-md border px-2 py-1.5 font-mono-tabular text-[11px] transition-colors ${
                        form.order_amount === amt
                          ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                          : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      {amt >= 1000 ? `${amt / 1000}k` : amt}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Category & Payment */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]">
                  Product Category
                </label>
                <select
                  value={form.product_category}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, product_category: e.target.value });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                >
                  {PRODUCT_CATEGORIES.map((c) => (
                    <option key={c} value={c}>
                      {c.replace(/_/g, " ")}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]">
                  Payment Method
                </label>
                <select
                  value={form.payment_method}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, payment_method: e.target.value });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-2 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                >
                  {PAYMENT_METHODS.map((pm) => (
                    <option key={pm} value={pm}>
                      {pm}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Tier & Time of day Pills */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]">
                  Delivery Tier
                </label>
                <div className="grid grid-cols-3 gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
                  {["Tier1", "Tier2", "Tier3"].map((tier) => (
                    <button
                      key={tier}
                      type="button"
                      onClick={() => {
                        setSelectedPreset("custom");
                        setForm({ ...form, delivery_pincode_tier: tier });
                      }}
                      className={`rounded py-1 font-mono-tabular text-[11px] font-medium transition-colors ${
                        form.delivery_pincode_tier === tier
                          ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {tier}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]">
                  Time Window
                </label>
                <div className="grid grid-cols-2 gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
                  {[
                    { id: "afternoon", label: "Day" },
                    { id: "night", label: "Night" },
                  ].map((tod) => (
                    <button
                      key={tod.id}
                      type="button"
                      onClick={() => {
                        setSelectedPreset("custom");
                        setForm({ ...form, time_of_day: tod.id });
                      }}
                      className={`rounded py-1 text-[11px] font-medium transition-colors ${
                        form.time_of_day === tod.id
                          ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-xs"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {tod.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Sliders: Return rate, Account age, Disputes */}
            <div className="space-y-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-3">
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="text-[var(--text-secondary)]">Customer Return Rate</span>
                  <span className="font-mono-tabular font-semibold text-[var(--text-primary)]">
                    {(form.customer_return_rate * 100).toFixed(0)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.95}
                  step={0.02}
                  value={form.customer_return_rate}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, customer_return_rate: parseFloat(e.target.value) });
                  }}
                  className="w-full accent-[var(--accent)]"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    Account Age (days)
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={3000}
                    value={form.customer_account_age_days}
                    onChange={(e) => {
                      setSelectedPreset("custom");
                      setForm({ ...form, customer_account_age_days: Math.max(0, Number(e.target.value)) });
                    }}
                    className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                    Prior Disputes
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={25}
                    value={form.customer_dispute_count}
                    onChange={(e) => {
                      setSelectedPreset("custom");
                      setForm({ ...form, customer_dispute_count: Math.max(0, Number(e.target.value)) });
                    }}
                    className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                  />
                </div>
              </div>
            </div>

            {/* Device & IP Fingerprints */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                  Device Fingerprint
                </label>
                <input
                  type="text"
                  value={form.device_fingerprint ?? ""}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, device_fingerprint: e.target.value });
                  }}
                  className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono-tabular text-[11px] text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                  Customer IP
                </label>
                <input
                  type="text"
                  value={form.customer_ip ?? ""}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, customer_ip: e.target.value });
                  }}
                  className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono-tabular text-[11px] text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
              </div>
            </div>

            {/* Behavioral Toggles */}
            <div className="grid grid-cols-2 gap-2 text-xs">
              <label className="flex cursor-pointer items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
                <span className="text-[var(--text-secondary)]">First Order</span>
                <input
                  type="checkbox"
                  checked={Boolean(form.first_order)}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, first_order: e.target.checked });
                  }}
                  className="h-3.5 w-3.5 accent-[var(--accent)]"
                />
              </label>

              <label className="flex cursor-pointer items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2">
                <span className="text-[var(--text-secondary)]">Stage 2 Groq LLM</span>
                <input
                  type="checkbox"
                  checked={form.enable_llm_review}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, enable_llm_review: e.target.checked });
                  }}
                  className="h-3.5 w-3.5 accent-[var(--accent)]"
                />
              </label>
            </div>

            {/* Action Buttons */}
            <div className="flex flex-col gap-2 pt-1 sm:flex-row">
              <button
                type="button"
                disabled={loading}
                onClick={() => void runScore(form)}
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-[var(--text-primary)] px-4 py-2.5 text-xs font-semibold text-[var(--bg-surface)] transition-opacity hover:opacity-90 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                {loading ? "Scoring..." : "Execute Cascade Screening"}
              </button>

              <button
                type="button"
                disabled={loading}
                onClick={handleFireRingMember}
                title="Commits an additional checkout from a new account sharing this device and IP to demonstrate CausalFeatureStore ring detection"
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2.5 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)] disabled:opacity-50"
              >
                <UserPlus className="h-3.5 w-3.5 text-[var(--high)]" />
                +1 Ring Member
              </button>
            </div>
          </div>
        </div>

        {/* Right: Decision Ticket, Spectrum, TreeSHAP & Causal Vector */}
        <div className="space-y-4 lg:col-span-7">
          {result && (
            <>
              {/* Tactile Architectural Decision Card (restrained perspective tilt) */}
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{
                  opacity: 1,
                  y: 0,
                  rotateX: tilt.rx,
                  rotateY: tilt.ry,
                }}
                transition={{ type: "spring", stiffness: 260, damping: 24 }}
                style={{ transformPerspective: 1200 }}
                onMouseMove={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const nx = (e.clientX - rect.left) / rect.width - 0.5;
                  const ny = (e.clientY - rect.top) / rect.height - 0.5;
                  setTilt({ rx: -ny * 2.2, ry: nx * 2.2 });
                }}
                onMouseLeave={() => setTilt({ rx: 0, ry: 0 })}
                className="card-surface rounded-xl p-5"
              >
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono-tabular text-xs font-semibold ${tone.bg} ${tone.text} ${tone.border}`}>
                        {band === "LOW" ? (
                          <ShieldCheck className="h-3.5 w-3.5" />
                        ) : (
                          <AlertCircle className="h-3.5 w-3.5" />
                        )}
                        {band} RISK
                      </span>
                      <span className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-tabular text-[11px] text-[var(--text-secondary)]">
                        {result.llm_invoked ? (
                          <>
                            <Sparkles className="h-3 w-3 text-[var(--accent)]" />
                            stage2_llm_grayzone
                          </>
                        ) : (
                          result.cascade_stage
                        )}
                      </span>
                      <span className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-tabular text-[11px] text-[var(--text-muted)]">
                        {resultSource === "live" ? "LIVE BACKEND" : "OFFLINE SANDBOX"}
                      </span>
                    </div>

                    <div className="mt-3 flex items-baseline gap-3">
                      <motion.span
                        key={result.risk_score}
                        initial={{ opacity: 0.4, y: 4 }}
                        animate={{ opacity: 1, y: 0 }}
                        className="font-mono-tabular text-4xl font-bold tracking-tight text-[var(--text-primary)]"
                      >
                        {result.risk_score}
                      </motion.span>
                      <span className="font-mono-tabular text-xs text-[var(--text-muted)]">
                        / 100 · p = {(result.calibrated_probability * 100).toFixed(2)}%
                      </span>
                    </div>
                  </div>

                  {/* Right KPI Mini-Grid */}
                  <div className="flex flex-wrap items-stretch gap-2.5">
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 px-3 py-2 text-right">
                      <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                        End-to-End
                      </div>
                      <div className="font-mono-tabular text-sm font-semibold text-[var(--text-primary)]">
                        {result.inference_time_ms.toFixed(2)} ms
                      </div>
                    </div>
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70 px-3 py-2 text-right">
                      <div className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                        Model Path
                      </div>
                      <div className="font-mono-tabular text-[11px] font-medium text-[var(--text-primary)]">
                        {result.model_used}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Calibrated Policy Threshold Spectrum */}
                <div className="mt-4">
                  <div className="mb-1.5 flex items-center justify-between font-mono-tabular text-[10px] text-[var(--text-muted)]">
                    <span>0 LOW</span>
                    <span>25 GRAY ZONE</span>
                    <span>37 COST-OPT</span>
                    <span>62 HIGH (88.6% PREC)</span>
                    <span>78 CRIT (98.9% PREC)</span>
                  </div>
                  <div className="relative h-3 w-full overflow-hidden rounded-full border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
                    {/* Band zones */}
                    <div className="absolute inset-y-0 left-0 w-[25%] bg-[var(--ok)]/15" />
                    <div className="absolute inset-y-0 left-[25%] w-[37%] bg-[var(--warn)]/15" />
                    <div className="absolute inset-y-0 left-[62%] w-[16%] bg-[var(--high)]/15" />
                    <div className="absolute inset-y-0 left-[78%] w-[22%] bg-[var(--crit)]/15" />

                    {/* Animated Score Bar */}
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.min(100, Math.max(2, result.risk_score))}%` }}
                      transition={{ type: "spring", stiffness: 220, damping: 26 }}
                      className={`relative h-full rounded-full ${tone.bar}`}
                    />
                  </div>
                </div>

                {/* Recommended Action & Cost */}
                <div className="mt-4 flex flex-col justify-between gap-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 p-3.5 sm:flex-row sm:items-center">
                  <div>
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Decision Policy Action
                    </div>
                    <div className="mt-0.5 text-sm font-medium text-[var(--text-primary)]">
                      {result.recommended_action}
                    </div>
                    <div className="mt-1 font-mono-tabular text-[11px] text-[var(--text-secondary)]">
                      FP Margin Estimate: {result.false_positive_cost}
                    </div>
                  </div>
                  {onOpenDisputeFromTxn && (
                    <button
                      type="button"
                      onClick={() => onOpenDisputeFromTxn(form)}
                      className="shrink-0 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)]"
                    >
                      Simulate Dispute &rarr;
                    </button>
                  )}
                </div>
              </motion.div>

              {/* TreeSHAP / Groq Attribution Breakdown + Causal Feature Vector */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
                {/* Reason Drivers */}
                <div className="card-surface rounded-xl p-4 md:col-span-7">
                  <div className="mb-3 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      {result.llm_invoked ? "Stage 2 Adjudication Drivers" : "Exact TreeSHAP Attribution"}
                    </h3>
                    <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                      {result.llm_invoked ? "80% ML / 20% LLM" : "pred_contribs=True"}
                    </span>
                  </div>

                  <div className="space-y-2.5">
                    {result.top_reasons.map((reason, idx) => {
                      const parsed = parseShapReason(reason);
                      const widthPct =
                        parsed.logOdds !== null
                          ? Math.min(100, Math.max(12, Math.abs(parsed.logOdds) * 60))
                          : 0;
                      const isNeg = parsed.logOdds !== null && parsed.logOdds < 0;

                      return (
                        <div key={`${idx}-${reason}`} className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 p-2.5">
                          <div className="flex items-start justify-between gap-2 text-xs">
                            <span className="font-medium text-[var(--text-primary)]">
                              {parsed.text}
                            </span>
                            {parsed.logOdds !== null && (
                              <span
                                className={`shrink-0 font-mono-tabular text-[11px] font-semibold ${
                                  isNeg ? "text-[var(--ok)]" : "text-[var(--high)]"
                                }`}
                              >
                                {parsed.logOdds >= 0 ? "+" : ""}
                                {parsed.logOdds.toFixed(2)}
                              </span>
                            )}
                          </div>
                          {parsed.logOdds !== null && (
                            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-hairline)]">
                              <motion.div
                                initial={{ width: 0 }}
                                animate={{ width: `${widthPct}%` }}
                                transition={{ duration: 0.35, delay: idx * 0.05 }}
                                className={`h-full rounded-full ${isNeg ? "bg-[var(--ok)]" : "bg-[var(--high)]"}`}
                              />
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* CausalFeatureStore Live Vector */}
                <div className="card-surface rounded-xl p-4 md:col-span-5">
                  <div className="mb-3 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Causal Feature Vector
                    </h3>
                    <Flame className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                  </div>

                  <div className="grid grid-cols-1 gap-2">
                    {[
                      { label: "tx_count_1h", val: result.causal_signals.tx_count_1h ?? 0, warn: (result.causal_signals.tx_count_1h ?? 0) >= 2 },
                      { label: "tx_count_24h", val: result.causal_signals.tx_count_24h ?? 0, warn: (result.causal_signals.tx_count_24h ?? 0) >= 3 },
                      { label: "amt_ratio_to_avg", val: `${(result.causal_signals.amt_ratio_to_user_avg ?? 1).toFixed(2)}x`, warn: (result.causal_signals.amt_ratio_to_user_avg ?? 1) >= 2.5 },
                      { label: "device_distinct_users", val: result.causal_signals.device_distinct_users_all ?? 0, warn: (result.causal_signals.device_distinct_users_all ?? 0) >= 1 },
                      { label: "ip_distinct_users", val: result.causal_signals.ip_distinct_users_all ?? 0, warn: (result.causal_signals.ip_distinct_users_all ?? 0) >= 1 },
                    ].map((sig) => (
                      <div
                        key={sig.label}
                        className={`flex items-center justify-between rounded-md border px-2.5 py-1.5 font-mono-tabular text-xs ${
                          sig.warn
                            ? "border-[var(--crit-border)] bg-[var(--crit-soft)] text-[var(--crit)]"
                            : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 text-[var(--text-secondary)]"
                        }`}
                      >
                        <span>{sig.label}</span>
                        <span className="font-semibold">{sig.val}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Raw Wire JSON & Copy cURL */}
              <div className="card-surface overflow-hidden rounded-xl">
                <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-4 py-2.5">
                  <button
                    type="button"
                    onClick={() => setShowWire((s) => !s)}
                    className="flex items-center gap-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  >
                    <Code2 className="h-3.5 w-3.5" />
                    {showWire ? "Hide Wire Inspector & cURL" : "Inspect Wire JSON & cURL"}
                  </button>
                  <button
                    type="button"
                    onClick={copyCurlCommand}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 font-mono-tabular text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  >
                    {copiedCurl ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                    {copiedCurl ? "Copied cURL" : "Copy cURL"}
                  </button>
                </div>

                {showWire && (
                  <div className="grid grid-cols-1 divide-y divide-[var(--border-hairline)] bg-[var(--bg-subtle)]/40 md:grid-cols-2 md:divide-x md:divide-y-0">
                    <div className="p-3">
                      <div className="mb-1.5 font-mono-tabular text-[10px] font-semibold uppercase text-[var(--text-muted)]">
                        cURL Request
                      </div>
                      <pre className="max-h-60 overflow-auto font-mono-tabular text-[11px] leading-relaxed text-[var(--text-secondary)]">
                        {curlPreview}
                      </pre>
                    </div>
                    <div className="p-3">
                      <div className="mb-1.5 font-mono-tabular text-[10px] font-semibold uppercase text-[var(--text-muted)]">
                        JSON Response
                      </div>
                      <pre className="max-h-60 overflow-auto font-mono-tabular text-[11px] leading-relaxed text-[var(--text-primary)]">
                        {JSON.stringify(result, null, 2)}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
