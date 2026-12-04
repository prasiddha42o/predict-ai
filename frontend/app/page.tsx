"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import type { Alert, HealthStatus, LiveAlertEvent, MachineSummary } from "@/lib/types";
import { useLiveFeed } from "@/lib/useLiveFeed";
import { AlertsPanel } from "@/components/AlertsPanel";
import { HealthBadge } from "@/components/HealthBadge";
import { StatTile } from "@/components/StatTile";

export default function DashboardPage() {
  const [machines, setMachines] = useState<MachineSummary[] | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [error, setError] = useState<string | null>(null);
  // Alerts arrive over the WebSocket the moment the backend raises,
  // escalates, resolves or acknowledges one -- this list is everything not
  // yet resolved. It used to be polled every 10 s, so a new critical alert
  // could sit unseen for up to 10 s and a recovered machine's alert never left.
  const onAlert = useCallback((event: LiveAlertEvent) => {
    setAlerts((prev) => applyAlertEvent(prev, event));
  }, []);
  const { ticksByMachine, connected } = useLiveFeed(onAlert);

  const refreshAlerts = useCallback(() => {
    api
      .listAlerts({ state: "open" })
      .then((page) => setAlerts(sortOpen(page.items)))
      .catch(() => {});
  }, []);

  useEffect(() => {
    api
      .listMachines()
      .then(setMachines)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  // A slow resync on top of the push, and a fresh one after every reconnect:
  // events sent while the socket was down are otherwise lost.
  useEffect(() => {
    if (!connected) return;
    refreshAlerts();
    const interval = setInterval(refreshAlerts, 60_000);
    return () => clearInterval(interval);
  }, [connected, refreshAlerts]);

  async function handleAcknowledge(id: number) {
    try {
      const updated = await api.acknowledgeAlert(id);
      setAlerts((prev) => applyAlertEvent(prev, { type: "alert", event: "acknowledged", alert: updated }));
      setError(null);
    } catch (err) {
      setError(`Could not acknowledge alert: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  // Live ticks overlay the REST snapshot -- same merge the detail page uses.
  const merged = useMemo(() => {
    if (!machines) return null;
    return machines.map((m) => {
      const tick = ticksByMachine[m.id];
      if (!tick) return m;
      return {
        ...m,
        latest_status: tick.prediction.status,
        latest_failure_probability: tick.prediction.failure_probability,
        latest_anomaly_score: tick.prediction.anomaly_score,
        latest_rul_cycles: tick.prediction.rul_cycles,
        latest_prediction_ts: tick.prediction.ts,
      };
    });
  }, [machines, ticksByMachine]);

  const counts = useMemo(() => {
    // "unknown" collects both never-scored machines (null) and machines whose
    // model didn't have enough data yet -- neither counts as healthy.
    const base: Record<HealthStatus, number> = {
      normal: 0,
      warning: 0,
      critical: 0,
      unknown: 0,
    };
    for (const m of merged ?? []) {
      base[m.latest_status ?? "unknown"] += 1;
    }
    return base;
  }, [merged]);

  return (
    <main className="mx-auto flex max-w-5xl flex-col gap-6 p-6">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold">PredictAI</h1>
          <p className="text-sm text-ink-muted">Machine health & failure risk, fleet-wide.</p>
        </div>
        <span className="flex items-center gap-1.5 text-xs text-ink-muted">
          <span
            className={`h-2 w-2 rounded-full ${connected ? "bg-status-good" : "bg-status-critical"}`}
            aria-hidden
          />
          {connected ? "Live" : "Reconnecting…"}
        </span>
      </header>

      {error && (
        <p className="rounded-lg border border-status-critical/30 bg-surface p-3 text-sm text-status-critical">
          {error}
        </p>
      )}

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <StatTile label="Machines" value={merged?.length ?? "—"} />
        <StatTile label="Healthy" value={counts.normal} tone="good" />
        <StatTile label="Warning" value={counts.warning} tone="warning" />
        <StatTile label="Critical" value={counts.critical} tone="critical" />
        <StatTile label="No data yet" value={counts.unknown} />
      </div>

      <section className="flex flex-col gap-2">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-medium text-ink-secondary">
            Open alerts {alerts.length > 0 && `(${alerts.length})`}
          </h2>
          <Link href="/alerts" className="text-sm text-series-1 hover:underline">
            Alert history →
          </Link>
        </div>
        <AlertsPanel alerts={alerts} onAcknowledge={handleAcknowledge} />
      </section>

      <section className="flex flex-col gap-2">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-medium text-ink-secondary">Fleet</h2>
          <div className="flex flex-wrap gap-4">
            <Link href="/planner" className="text-sm text-series-1 hover:underline">
              Maintenance planner →
            </Link>
            <Link href="/analytics" className="text-sm text-series-1 hover:underline">
              Analytics →
            </Link>
            <Link href="/monitoring" className="text-sm text-series-1 hover:underline">
              Model monitoring →
            </Link>
            <Link href="/maintenance" className="text-sm text-series-1 hover:underline">
              Maintenance history →
            </Link>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {merged?.map((m) => (
            <Link
              key={m.id}
              href={`/machines/${m.id}`}
              className="flex items-center justify-between rounded-lg border border-border bg-surface p-3 hover:bg-background"
            >
              <div>
                <div className="text-sm font-medium">{m.name}</div>
                <div className="text-xs text-ink-muted">
                  {m.machine_type === "milling"
                    ? `Milling machine · type ${m.quality_type ?? "—"}`
                    : "Turbofan engine"}
                </div>
              </div>
              <div className="flex items-center gap-3">
                {m.machine_type === "milling" && m.latest_failure_probability != null && (
                  <span className="text-sm tabular-nums text-ink-secondary">
                    {(m.latest_failure_probability * 100).toFixed(0)}% risk
                  </span>
                )}
                {m.machine_type === "turbofan" && m.latest_rul_cycles != null && (
                  <span className="text-sm tabular-nums text-ink-secondary">
                    {m.latest_rul_cycles.toFixed(0)} cycles left
                  </span>
                )}
                <HealthBadge status={m.latest_status} />
              </div>
            </Link>
          ))}
        </div>

        {merged?.length === 0 && (
          <p className="text-sm text-ink-muted">
            No machines yet — run <code>python -m app.seed</code> in the backend.
          </p>
        )}
      </section>
    </main>
  );
}

function applyAlertEvent(alerts: Alert[], { event, alert }: LiveAlertEvent): Alert[] {
  const rest = alerts.filter((a) => a.id !== alert.id);
  return event === "resolved" ? rest : sortOpen([...rest, alert]);
}

// Open alerts: needs-attention first, then newest first.
function sortOpen(alerts: Alert[]): Alert[] {
  return [...alerts].sort(
    (a, b) =>
      Number(a.state !== "active") - Number(b.state !== "active") ||
      b.ts.localeCompare(a.ts) ||
      b.id - a.id
  );
}
