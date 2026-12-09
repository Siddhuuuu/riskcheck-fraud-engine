import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  FileText,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { DISPUTE_PRESETS, PAYMENT_METHODS, PRODUCT_CATEGORIES, REASON_CODE_LABELS } from "../data/presets";
import { generateDispute } from "../lib/api";
import type { ChargebackRequest, ChargebackResponse } from "../types";

interface ChargebackDefenseViewProps {
  demoSandbox: boolean;
  healthReady?: boolean;
  externalPayload?: ChargebackRequest | null;
  onClearExternalPayload?: () => void;
}

type DisputeSubTab = "letter" | "evidence" | "audit" | "wire";

function renderInlineBold(line: string) {
  const parts = line.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) =>
    part.startsWith("**") && part.endsWith("**") ? (
      <strong key={idx} className="font-semibold text-[var(--text-primary)]">
        {part.slice(2, -2)}
      </strong>
    ) : (
      <span key={idx}>{part}</span>
    )
  );
}

export function ChargebackDefenseView({
  demoSandbox,
  healthReady = true,
  externalPayload,
  onClearExternalPayload,
}: ChargebackDefenseViewProps) {
  const [selectedPreset, setSelectedPreset] = useState<string>(DISPUTE_PRESETS[0].id);
  const [form, setForm] = useState<ChargebackRequest>(DISPUTE_PRESETS[0].payload);
  const [result, setResult] = useState<ChargebackResponse | null>(null);
  const [resultSource, setResultSource] = useState<"live" | "sandbox">("live");
  const [loading, setLoading] = useState(false);
  const [activeSubTab, setActiveSubTab] = useState<DisputeSubTab>("letter");
  const [copiedLetter, setCopiedLetter] = useState(false);
  const [copiedCurl, setCopiedCurl] = useState(false);

  async function runDispute(payload: ChargebackRequest) {
    setLoading(true);
    try {
      const { data, source } = await generateDispute(payload, demoSandbox);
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
      void runDispute(externalPayload);
      onClearExternalPayload?.();
    } else if (!result || (resultSource === "sandbox" && !demoSandbox)) {
      void runDispute(form);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalPayload, healthReady, demoSandbox]);

  function applyPreset(id: string) {
    const p = DISPUTE_PRESETS.find((x) => x.id === id);
    if (!p) return;
    setSelectedPreset(p.id);
    const next = { ...p.payload };
    setForm(next);
    void runDispute(next);
  }

  function handleCopyLetter() {
    if (!result) return;
    void navigator.clipboard.writeText(result.dispute_letter);
    setCopiedLetter(true);
    window.setTimeout(() => setCopiedLetter(false), 1400);
  }

  function handleCopyCurl() {
    const body = JSON.stringify(form).replace(/"/g, '\\"');
    const cmd = `curl -X POST http://127.0.0.1:8000/api/dispute -H "Content-Type: application/json" -d "${body}"`;
    void navigator.clipboard.writeText(cmd);
    setCopiedCurl(true);
    window.setTimeout(() => setCopiedCurl(false), 1400);
  }

  const auditChecks = result
    ? [
        {
          gate: "OTP / 2FA Integrity",
          rule: "Blocks affirmative OTP claims when delivery_otp_verified=False",
          ok: !result.hallucination_flags.some((f) => f.toLowerCase().includes("otp")),
        },
        {
          gate: "Tracking & Carrier Proof",
          rule: "Blocks invented tracking numbers or unverified courier names (Delhivery, BlueDart, etc.)",
          ok: !result.hallucination_flags.some((f) =>
            f.toLowerCase().includes("tracking") || f.toLowerCase().includes("carrier")
          ),
        },
        {
          gate: "Synthetic PII Suppression",
          rule: "Blocks invented merchant email addresses, phone numbers, and fake seals",
          ok: !result.hallucination_flags.some((f) =>
            f.toLowerCase().includes("email") || f.toLowerCase().includes("phone") || f.toLowerCase().includes("seal")
          ),
        },
        {
          gate: "Missing Evidence Truthfulness",
          rule: "Blocks fabricated customer outreach claims when customer_communication is missing",
          ok: !result.hallucination_flags.some((f) => f.toLowerCase().includes("outreach")),
        },
        {
          gate: "Prompt-Aligned Anchor Citations",
          rule: "Checks normalized Order ID, Reason Code, and evidence artifacts (>= 100%)",
          ok: result.evidence_citation_rate >= 0.99,
        },
      ]
    : [];

  return (
    <div className="space-y-4">
      {/* Presets Strip */}
      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
        {DISPUTE_PRESETS.map((preset) => {
          const active = selectedPreset === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset.id)}
              className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all ${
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
              <p className="mt-1 text-[11px] leading-snug text-[var(--text-secondary)]">
                {preset.subtitle}
              </p>
            </button>
          );
        })}
      </div>

      {/* Main Split */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left Form */}
        <div className="card-surface rounded-xl p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between border-b border-[var(--border-hairline)] pb-3">
            <div className="flex items-center gap-2">
              <Scale className="h-4 w-4 text-[var(--text-secondary)]" />
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                Chargeback Case Facts
              </h2>
            </div>
            <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
              POST /api/dispute
            </span>
          </div>

          <div className="space-y-3.5">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-[var(--text-secondary)]">
                  Merchant Name
                </label>
                <input
                  type="text"
                  value={form.merchant_name}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, merchant_name: e.target.value });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-2 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-[var(--text-secondary)]">
                  Order ID
                </label>
                <input
                  type="text"
                  value={form.order_id}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, order_id: e.target.value });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-2 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-[var(--text-secondary)]">
                Reason Code &amp; Network Ruleset
              </label>
              <select
                value={form.reason_code}
                onChange={(e) => {
                  setSelectedPreset("custom");
                  setForm({ ...form, reason_code: e.target.value });
                }}
                className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-2 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
              >
                {Object.entries(REASON_CODE_LABELS).map(([code, meta]) => (
                  <option key={code} value={code}>
                    {meta.label} ({meta.network} · {meta.deadline}d SLA)
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                  Amount (₹)
                </label>
                <input
                  type="number"
                  value={form.order_amount ?? 0}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, order_amount: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                  Category
                </label>
                <select
                  value={form.product_category ?? "electronics"}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, product_category: e.target.value });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                >
                  {PRODUCT_CATEGORIES.map((c) => (
                    <option key={c} value={c}>
                      {c.replace(/_/g, " ")}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                  Payment
                </label>
                <select
                  value={form.payment_method ?? "credit_card"}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, payment_method: e.target.value });
                  }}
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1.5 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                >
                  {PAYMENT_METHODS.map((pm) => (
                    <option key={pm} value={pm}>
                      {pm}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                  Tracking ID (leave blank to omit)
                </label>
                <input
                  type="text"
                  value={form.delivery_tracking_id ?? ""}
                  onChange={(e) => {
                    setSelectedPreset("custom");
                    setForm({ ...form, delivery_tracking_id: e.target.value || null });
                  }}
                  placeholder="DLVY-2847291"
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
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
                    setForm({ ...form, customer_ip: e.target.value || null });
                  }}
                  placeholder="49.206.10.12"
                  className="w-full rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                />
              </div>
            </div>

            {/* Verified Signal Toggles */}
            <div className="grid grid-cols-2 gap-2 text-xs">
              {[
                { key: "delivery_confirmed", label: "Delivery Confirmed" },
                { key: "delivery_otp_verified", label: "OTP Verified" },
                { key: "customer_login_post_delivery", label: "Post-Delivery Login" },
                { key: "return_requested", label: "Return Requested" },
              ].map((toggle) => (
                <label
                  key={toggle.key}
                  className="flex cursor-pointer items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/50 px-3 py-2"
                >
                  <span className="text-[var(--text-secondary)]">{toggle.label}</span>
                  <input
                    type="checkbox"
                    checked={Boolean(form[toggle.key as keyof ChargebackRequest])}
                    onChange={(e) => {
                      setSelectedPreset("custom");
                      setForm({ ...form, [toggle.key]: e.target.checked });
                    }}
                    className="h-3.5 w-3.5 accent-[var(--accent)]"
                  />
                </label>
              ))}
            </div>

            <button
              type="button"
              disabled={loading}
              onClick={() => void runDispute(form)}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--text-primary)] px-4 py-2.5 text-xs font-semibold text-[var(--bg-surface)] transition-opacity hover:opacity-90 disabled:opacity-50"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {loading ? "Drafting & Auditing Rebuttal..." : "Generate Grounded Dispute Package"}
            </button>
          </div>
        </div>

        {/* Right Result Workspace */}
        <div className="space-y-4 lg:col-span-7">
          {result && (
            <>
              {/* 4 KPI Summary Cards */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="card-surface rounded-xl p-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Win Probability
                  </div>
                  <div className="mt-1 font-mono-tabular text-2xl font-bold text-[var(--text-primary)]">
                    {(result.win_probability * 100).toFixed(0)}%
                  </div>
                  <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                    {result.network} · {result.reason_code}
                  </div>
                </div>

                <div className="card-surface rounded-xl p-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Citation Coverage
                  </div>
                  <div
                    className={`mt-1 font-mono-tabular text-2xl font-bold ${
                      result.evidence_citation_rate >= 0.99 ? "text-[var(--ok)]" : "text-[var(--warn)]"
                    }`}
                  >
                    {(result.evidence_citation_rate * 100).toFixed(0)}%
                  </div>
                  <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                    Completeness {(result.evidence_completeness * 100).toFixed(0)}%
                  </div>
                </div>

                <div className="card-surface rounded-xl p-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Filing Window
                  </div>
                  <div className="mt-1 flex items-baseline gap-1 font-mono-tabular text-2xl font-bold text-[var(--text-primary)]">
                    {result.days_remaining}d
                  </div>
                  <div className="mt-0.5 flex items-center gap-1 font-mono-tabular text-[11px] text-[var(--text-secondary)]">
                    <Clock className="h-3 w-3" />
                    {result.filing_deadline}
                  </div>
                </div>

                <div className="card-surface rounded-xl p-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Generation Time
                  </div>
                  <div className="mt-1 font-mono-tabular text-2xl font-bold text-[var(--text-primary)]">
                    {result.generation_time_seconds.toFixed(2)}s
                  </div>
                  <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                    Saves {result.ops_time_saved_minutes}m ops time
                  </div>
                </div>
              </div>

              {/* Zero-Fabrication Groundedness Status Strip */}
              <div
                className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-4 py-3 ${
                  result.groundedness_passed
                    ? "border-[var(--ok-border)] bg-[var(--ok-soft)]/70"
                    : "border-[var(--crit-border)] bg-[var(--crit-soft)]"
                }`}
              >
                <div className="flex items-center gap-2.5">
                  {result.groundedness_passed ? (
                    <ShieldCheck className="h-4 w-4 text-[var(--ok)]" />
                  ) : (
                    <ShieldAlert className="h-4 w-4 text-[var(--crit)]" />
                  )}
                  <div>
                    <div className="text-xs font-semibold text-[var(--text-primary)]">
                      {result.groundedness_passed
                        ? "Zero-Fabrication Groundedness Audit Passed"
                        : "Hallucination Detected — Auto-Reverted to Deterministic Grounded Template"}
                    </div>
                    {result.hallucination_flags.length > 0 && (
                      <div className="mt-0.5 text-[11px] text-[var(--crit)]">
                        Flags: {result.hallucination_flags.join(" | ")}
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-1.5 font-mono-tabular text-[11px]">
                  <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--text-secondary)]">
                    {result.model_used}
                  </span>
                  <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2 py-0.5 text-[var(--text-muted)]">
                    {resultSource === "live" ? "LIVE" : "SANDBOX"} · {result.circuit_state}
                  </span>
                </div>
              </div>

              {/* Sub-Tabbed Content Sheet */}
              <div className="card-surface overflow-hidden rounded-xl">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2">
                  <div className="flex items-center gap-1">
                    {(
                      [
                        { id: "letter", label: "Rebuttal Letter", icon: FileText },
                        { id: "evidence", label: "Evidence Checklist", icon: CheckCircle2 },
                        { id: "audit", label: "Deterministic Audit Gates", icon: ShieldCheck },
                        { id: "wire", label: "cURL & JSON", icon: Scale },
                      ] as const
                    ).map((t) => {
                      const Icon = t.icon;
                      const active = activeSubTab === t.id;
                      return (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() => setActiveSubTab(t.id)}
                          className={`relative flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                            active
                              ? "text-[var(--text-primary)]"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          {active && (
                            <motion.span
                              layoutId="dispute-subtab"
                              className="absolute inset-0 rounded-md bg-[var(--bg-subtle)]"
                              transition={{ type: "spring", stiffness: 400, damping: 32 }}
                            />
                          )}
                          <Icon className="relative z-10 h-3.5 w-3.5" />
                          <span className="relative z-10">{t.label}</span>
                        </button>
                      );
                    })}
                  </div>

                  <button
                    type="button"
                    onClick={handleCopyLetter}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1 font-mono-tabular text-[11px] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                  >
                    {copiedLetter ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                    {copiedLetter ? "Copied" : "Copy Letter"}
                  </button>
                </div>

                <div className="p-4">
                  {activeSubTab === "letter" && (
                    <div className="space-y-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/40 p-5 text-[13px] leading-relaxed text-[var(--text-primary)]">
                      {result.dispute_letter.split("\n").map((rawLine, i) => {
                        const line = rawLine.trimEnd();
                        if (!line.trim()) return <div key={i} className="h-2" />;
                        if (/^=+$/.test(line.trim())) {
                          return <hr key={i} className="border-[var(--border-hairline)]" />;
                        }
                        if (/^\*\*[^*]+\*\*$/.test(line.trim())) {
                          return (
                            <h4
                              key={i}
                              className="pt-2 text-xs font-bold uppercase tracking-wider text-[var(--text-primary)]"
                            >
                              {line.trim().slice(2, -2)}
                            </h4>
                          );
                        }
                        return (
                          <div key={i} className="whitespace-pre-wrap">
                            {renderInlineBold(line)}
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {activeSubTab === "evidence" && (
                    <div className="space-y-2">
                      {result.evidence_items.map((item) => {
                        const found = item.status === "found";
                        return (
                          <div
                            key={item.evidence_type}
                            className="flex items-center justify-between gap-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/40 px-3.5 py-2.5"
                          >
                            <div className="flex items-center gap-2.5">
                              {found ? (
                                <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--ok)]" />
                              ) : (
                                <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--warn)]" />
                              )}
                              <div>
                                <div className="font-mono-tabular text-xs font-semibold text-[var(--text-primary)]">
                                  {item.evidence_type}
                                </div>
                                <div className="text-xs text-[var(--text-secondary)]">
                                  {item.detail}
                                </div>
                              </div>
                            </div>

                            <span
                              className={`rounded px-2 py-0.5 font-mono-tabular text-[10px] font-semibold uppercase ${
                                found
                                  ? "bg-[var(--ok-soft)] text-[var(--ok)] border border-[var(--ok-border)]"
                                  : "bg-[var(--warn-soft)] text-[var(--warn)] border border-[var(--warn-border)]"
                              }`}
                            >
                              {item.status}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {activeSubTab === "audit" && (
                    <div className="space-y-2.5">
                      {auditChecks.map((check) => (
                        <div
                          key={check.gate}
                          className="flex items-start justify-between gap-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/40 px-3.5 py-2.5"
                        >
                          <div>
                            <div className="text-xs font-semibold text-[var(--text-primary)]">
                              {check.gate}
                            </div>
                            <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                              {check.rule}
                            </div>
                          </div>
                          <span
                            className={`shrink-0 rounded px-2 py-0.5 font-mono-tabular text-[10px] font-semibold ${
                              check.ok
                                ? "bg-[var(--ok-soft)] text-[var(--ok)] border border-[var(--ok-border)]"
                                : "bg-[var(--crit-soft)] text-[var(--crit)] border border-[var(--crit-border)]"
                            }`}
                          >
                            {check.ok ? "VERIFIED" : "TRIGGERED"}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {activeSubTab === "wire" && (
                    <div className="space-y-3">
                      <div className="flex justify-end">
                        <button
                          type="button"
                          onClick={handleCopyCurl}
                          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 font-mono-tabular text-[11px] text-[var(--text-secondary)]"
                        >
                          {copiedCurl ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                          {copiedCurl ? "Copied cURL" : "Copy cURL"}
                        </button>
                      </div>
                      <pre className="max-h-72 overflow-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60 p-3 font-mono-tabular text-[11px] text-[var(--text-primary)]">
                        {JSON.stringify(result, null, 2)}
                      </pre>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
