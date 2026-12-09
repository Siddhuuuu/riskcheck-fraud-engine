import { motion } from "framer-motion";
import { ArrowRight, Cpu, Database, GitBranch, Sparkles, ShieldAlert } from "lucide-react";

interface CascadePipelineStripProps {
  activeStage: "idle" | "stage1_ml" | "stage2_llm_grayzone" | "fallback";
  latencyMs?: number;
  llmInvoked?: boolean;
  calibratedProb?: number;
}

export function CascadePipelineStrip({
  activeStage,
  latencyMs,
  llmInvoked,
  calibratedProb,
}: CascadePipelineStripProps) {
  const stage1Active = activeStage === "stage1_ml" || activeStage === "stage2_llm_grayzone";
  const stage2Active = activeStage === "stage2_llm_grayzone" || Boolean(llmInvoked);

  const nodes = [
    {
      id: "causal",
      title: "1. CausalStore",
      detail: "1h/24h velocity & ring fan-out (O(1))",
      icon: Database,
      active: stage1Active,
      timing: stage1Active ? "< 0.3 ms" : "Warm 10k",
    },
    {
      id: "ml",
      title: "2. XGB + LGB + Platt",
      detail: "Zero-leakage ensemble + TreeSHAP",
      icon: Cpu,
      active: stage1Active,
      timing: stage1Active && !stage2Active && latencyMs ? `${latencyMs.toFixed(2)} ms` : "~2.6 ms",
    },
    {
      id: "router",
      title: "3. Cascade Router",
      detail:
        calibratedProb !== undefined
          ? `p = ${calibratedProb.toFixed(3)} · Gray Zone [0.25, 0.70]`
          : "Gray Zone [0.25, 0.70] routing",
      icon: GitBranch,
      active: stage1Active,
      timing: stage2Active ? "Stage 2" : stage1Active ? "Fast Exit" : "Standby",
    },
    {
      id: "llm",
      title: "4. Stage 2 Groq",
      detail: "80% Stage-1 anchor + breaker",
      icon: stage2Active ? Sparkles : ShieldAlert,
      active: stage2Active,
      timing: stage2Active && latencyMs ? `${latencyMs.toFixed(0)} ms` : "Bypassed",
    },
  ];

  return (
    <div className="card-surface rounded-xl p-3.5">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono-tabular text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
          Live Two-Stage Inference Architecture
        </span>
        <span className="font-mono-tabular text-[11px] text-[var(--text-secondary)]">
          Stage 1 handles clear pass/block in &lt;5 ms; Stage 2 adjudicates borderline risk
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-4">
        {nodes.map((node, idx) => {
          const Icon = node.icon;
          const highlighted = node.active;
          return (
            <div key={node.id} className="flex items-stretch gap-2">
              <motion.div
                layout
                transition={{ duration: 0.2 }}
                className={`flex w-full flex-col justify-between rounded-lg border px-3 py-2.5 transition-colors ${
                  highlighted
                    ? node.id === "llm" && stage2Active
                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                      : "border-[var(--ok-border)] bg-[var(--ok-soft)]/60"
                    : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]/70"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <Icon
                      className={`h-3.5 w-3.5 shrink-0 ${
                        highlighted
                          ? node.id === "llm" && stage2Active
                            ? "text-[var(--accent)]"
                            : "text-[var(--ok)]"
                          : "text-[var(--text-muted)]"
                      }`}
                    />
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      {node.title}
                    </span>
                  </div>

                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 font-mono-tabular text-[10px] font-medium ${
                      highlighted
                        ? node.id === "llm" && stage2Active
                          ? "bg-[var(--bg-surface)] text-[var(--accent)] border border-[var(--accent-border)]"
                          : "bg-[var(--bg-surface)] text-[var(--ok)] border border-[var(--ok-border)]"
                        : "text-[var(--text-muted)]"
                    }`}
                  >
                    {node.timing}
                  </span>
                </div>

                <p className="mt-1 text-[11px] leading-snug text-[var(--text-secondary)]">
                  {node.detail}
                </p>
              </motion.div>

              {idx < nodes.length - 1 && (
                <div className="hidden items-center text-[var(--text-muted)] xl:flex">
                  <ArrowRight className="h-3.5 w-3.5 shrink-0" />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
