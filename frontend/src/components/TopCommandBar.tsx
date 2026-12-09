import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Activity,
  BarChart3,
  Check,
  Database,
  FileCheck2,
  Moon,
  RefreshCw,
  Server,
  Settings2,
  Shield,
  Sun,
} from "lucide-react";
import type { HealthResponse } from "../types";
import { getApiBase, setApiBase } from "../lib/api";

export type NavTab = "score" | "dispute" | "benchmarks" | "ledger";

interface TopCommandBarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  health: HealthResponse | null;
  isLive: boolean;
  demoSandbox: boolean;
  onToggleSandbox: () => void;
  onRefreshHealth: () => void;
  darkMode: boolean;
  onToggleDark: () => void;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: typeof Activity; shortcut: string }> = [
  { id: "score", label: "Cascade Scorer", icon: Activity, shortcut: "1" },
  { id: "dispute", label: "Chargeback Defense", icon: FileCheck2, shortcut: "2" },
  { id: "benchmarks", label: "ML Benchmarks", icon: BarChart3, shortcut: "3" },
  { id: "ledger", label: "Ledger & Telemetry", icon: Database, shortcut: "4" },
];

export function TopCommandBar({
  activeTab,
  onTabChange,
  health,
  isLive,
  demoSandbox,
  onToggleSandbox,
  onRefreshHealth,
  darkMode,
  onToggleDark,
}: TopCommandBarProps) {
  const [showEndpointMenu, setShowEndpointMenu] = useState(false);
  const [apiInput, setApiInput] = useState(getApiBase());
  const [savedFlag, setSavedFlag] = useState(false);

  const breakerState = health?.llm_circuit_breaker?.state ?? "CLOSED";
  const breakerTone =
    breakerState === "CLOSED"
      ? "text-[var(--ok)] bg-[var(--ok-soft)] border-[var(--ok-border)]"
      : breakerState === "HALF_OPEN"
      ? "text-[var(--warn)] bg-[var(--warn-soft)] border-[var(--warn-border)]"
      : "text-[var(--crit)] bg-[var(--crit-soft)] border-[var(--crit-border)]";

  function handleSaveEndpoint() {
    setApiBase(apiInput);
    setSavedFlag(true);
    onRefreshHealth();
    window.setTimeout(() => {
      setSavedFlag(false);
      setShowEndpointMenu(false);
    }, 650);
  }

  return (
    <header className="sticky top-0 z-40 border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        {/* Brand Wordmark */}
        <div className="flex items-center gap-6">
          <button
            type="button"
            onClick={() => onTabChange("score")}
            className="flex items-center gap-2.5 text-left focus:outline-none"
          >
            <span className="flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-strong)] bg-[var(--text-primary)] text-[var(--bg-surface)]">
              <Shield className="h-4 w-4 stroke-[2.2]" />
            </span>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-[15px] font-semibold tracking-tight text-[var(--text-primary)]">
                  RiskCheck
                </span>
                <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-tabular text-[10px] font-medium text-[var(--text-secondary)]">
                  v2.0
                </span>
              </div>
              <p className="hidden text-[11px] text-[var(--text-muted)] sm:block">
                Causal Fraud Cascade &amp; Dispute Engine
              </p>
            </div>
          </button>

          {/* Navigation Tabs with Framer Motion shared active indicator */}
          <nav className="flex items-center gap-1 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onTabChange(item.id)}
                  className={`relative flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    isActive
                      ? "text-[var(--text-primary)]"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {isActive && (
                    <motion.span
                      layoutId="nav-pill"
                      transition={{ type: "spring", stiffness: 420, damping: 34 }}
                      className="absolute inset-0 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] shadow-xs"
                    />
                  )}
                  <Icon className="relative z-10 h-3.5 w-3.5" />
                  <span className="relative z-10 hidden md:inline">{item.label}</span>
                  <span className="relative z-10 md:hidden">{item.label.split(" ")[0]}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Right Telemetry Controls */}
        <div className="flex items-center gap-2">
          {/* ML Artifact & Feature Store Telemetry */}
          {health && !demoSandbox && (
            <div className="hidden items-center gap-2 xl:flex">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 font-mono-tabular text-[11px] text-[var(--text-secondary)]">
                <Server className="h-3 w-3 text-[var(--text-muted)]" />
                {health.feature_store_events.toLocaleString()} causal events
              </span>
              <span className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono-tabular text-[11px] font-medium ${breakerTone}`}>
                LLM Circuit: {breakerState}
              </span>
            </div>
          )}

          {/* Live / Sandbox Mode Toggle */}
          <button
            type="button"
            onClick={onToggleSandbox}
            title="Toggle between live FastAPI backend and built-in offline demo sandbox"
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 font-mono-tabular text-[11px] font-medium transition-colors ${
              isLive && !demoSandbox
                ? "border-[var(--ok-border)] bg-[var(--ok-soft)] text-[var(--ok)]"
                : "border-[var(--warn-border)] bg-[var(--warn-soft)] text-[var(--warn)]"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isLive && !demoSandbox ? "bg-[var(--ok)] animate-pulse" : "bg-[var(--warn)]"
              }`}
            />
            {isLive && !demoSandbox ? "LIVE API" : "DEMO SANDBOX"}
          </button>

          {/* Refresh Health */}
          <button
            type="button"
            onClick={onRefreshHealth}
            aria-label="Refresh API health"
            className="flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>

          {/* API Base URL Popover */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setShowEndpointMenu((prev) => !prev)}
              aria-label="Configure backend API URL"
              className="flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
            >
              <Settings2 className="h-3.5 w-3.5" />
            </button>

            <AnimatePresence>
              {showEndpointMenu && (
                <motion.div
                  initial={{ opacity: 0, y: 6, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: 4, scale: 0.98 }}
                  transition={{ duration: 0.14 }}
                  className="card-surface absolute right-0 mt-2 w-80 rounded-lg p-3.5 shadow-xl"
                >
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      FastAPI Endpoint Override
                    </span>
                    <span className="font-mono-tabular text-[10px] text-[var(--text-muted)]">
                      CORS enabled
                    </span>
                  </div>
                  <p className="mb-2.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                    Leave blank for same-origin <code className="font-mono-tabular">/api</code> proxy, or enter a deployed Render / HuggingFace URL.
                  </p>
                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      value={apiInput}
                      onChange={(e) => setApiInput(e.target.value)}
                      placeholder="http://127.0.0.1:8000"
                      className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={handleSaveEndpoint}
                      className="inline-flex shrink-0 items-center gap-1 rounded-md bg-[var(--text-primary)] px-2.5 py-1.5 text-xs font-medium text-[var(--bg-surface)] hover:opacity-90"
                    >
                      {savedFlag ? <Check className="h-3.5 w-3.5" /> : "Apply"}
                    </button>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Light / Dark Architectural Mode Toggle */}
          <button
            type="button"
            onClick={onToggleDark}
            aria-label="Toggle color theme"
            className="flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--text-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          >
            {darkMode ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>
    </header>
  );
}
