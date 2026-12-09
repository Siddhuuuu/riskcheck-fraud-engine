import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { BenchmarksView } from "./components/BenchmarksView";
import { ChargebackDefenseView } from "./components/ChargebackDefenseView";
import { ScoreSimulatorView } from "./components/ScoreSimulatorView";
import { TopCommandBar, type NavTab } from "./components/TopCommandBar";
import { TransactionsTelemetryView } from "./components/TransactionsTelemetryView";
import { checkHealth } from "./lib/api";
import type { ChargebackRequest, HealthResponse, RiskScoreRequest } from "./types";

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("score");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isLive, setIsLive] = useState<boolean>(false);
  const [healthReady, setHealthReady] = useState<boolean>(false);
  const [demoSandbox, setDemoSandbox] = useState<boolean>(false);
  const [darkMode, setDarkMode] = useState<boolean>(false);

  const [pendingScorePayload, setPendingScorePayload] = useState<RiskScoreRequest | null>(null);
  const [pendingDisputePayload, setPendingDisputePayload] = useState<ChargebackRequest | null>(null);

  async function refreshHealth() {
    const res = await checkHealth();
    if (res.ok) {
      setHealth(res.data);
      setIsLive(true);
    } else {
      setHealth(null);
      setIsLive(false);
    }
    setHealthReady(true);
  }

  useEffect(() => {
    void refreshHealth();
    const timer = window.setInterval(() => {
      void refreshHealth();
    }, 15000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add("dark");
    else root.classList.remove("dark");
  }, [darkMode]);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || target?.isContentEditable) return;
      if (e.key === "1") setActiveTab("score");
      if (e.key === "2") setActiveTab("dispute");
      if (e.key === "3") setActiveTab("benchmarks");
      if (e.key === "4") setActiveTab("ledger");
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  function handleOpenDisputeFromTxn(req: RiskScoreRequest) {
    setPendingDisputePayload({
      transaction_id: req.transaction_id,
      order_id: `ORD-${req.transaction_id.replace(/[^A-Za-z0-9]/g, "").slice(-6) || "101"}`,
      reason_code: "4855",
      merchant_name: req.merchant_id || "Apex Electronics",
      order_amount: req.order_amount,
      product_category: req.product_category,
      payment_method: req.payment_method,
      delivery_tracking_id: "DLVY-2847291",
      delivery_confirmed: true,
      delivery_otp_verified: true,
      customer_ip: req.customer_ip || "49.206.10.12",
      device_fingerprint: req.device_fingerprint || "Android-Chrome-Guest01",
      customer_login_post_delivery: false,
      return_requested: false,
    });
    setActiveTab("dispute");
  }

  function handleReplayFromLedger(req: RiskScoreRequest) {
    setPendingScorePayload(req);
    setActiveTab("score");
  }

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] bg-architectural-grid text-[var(--text-primary)]">
      <TopCommandBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        isLive={isLive}
        demoSandbox={demoSandbox || !isLive}
        onToggleSandbox={() => setDemoSandbox((prev) => !prev)}
        onRefreshHealth={() => void refreshHealth()}
        darkMode={darkMode}
        onToggleDark={() => setDarkMode((prev) => !prev)}
      />

      <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
        <AnimatePresence mode="wait">
          <motion.div
            key={activeTab}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
          >
            {activeTab === "score" && (
              <ScoreSimulatorView
                demoSandbox={demoSandbox || !isLive}
                healthReady={healthReady}
                externalPayload={pendingScorePayload}
                onClearExternalPayload={() => setPendingScorePayload(null)}
                onOpenDisputeFromTxn={handleOpenDisputeFromTxn}
              />
            )}

            {activeTab === "dispute" && (
              <ChargebackDefenseView
                demoSandbox={demoSandbox || !isLive}
                healthReady={healthReady}
                externalPayload={pendingDisputePayload}
                onClearExternalPayload={() => setPendingDisputePayload(null)}
              />
            )}

            {activeTab === "benchmarks" && <BenchmarksView />}

            {activeTab === "ledger" && (
              <TransactionsTelemetryView
                demoSandbox={demoSandbox || !isLive}
                onReplayTransaction={handleReplayFromLedger}
              />
            )}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}

export default App;
