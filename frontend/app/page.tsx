"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import type { Alert, HealthStatus, LiveAlertEvent, MachineSummary } from "@/lib/types";
import { useLiveFeed } from "@/lib/useLiveFeed";
import {
  applyFleetFilters,
  DEFAULT_FILTERS,
  type FleetFilters,
  type SortKey,
  type StatusFilter,
} from "@/lib/fleet";
import { AlertsPanel } from "@/components/AlertsPanel";
import { HealthBadge } from "@/components/HealthBadge";
import { StatTile } from "@/components/StatTile";

export default function DashboardPage() {
  const [machines, setMachines] = useState<MachineSummary[] | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [filters, setFilters] = useState<FleetFilters>(DEFAULT_FILTERS);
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

  const visible = useMemo(() => applyFleetFilters(merged ?? [], filters), [merged, filters]);

  return (
    <main className="mx-auto flex max-w-5xl flex-col gap-6 p-6">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold">Fleet</h1>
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
        <div className="flex items-baseline justify-between">
          <h2 className="text-sm font-medium text-ink-secondary">Machines</h2>
          {merged && (
            <span className="text-xs tabular-nums text-ink-muted">
              {visible.length === merged.length
                ? `${merged.length} machines`
                : `${visible.length} of ${merged.length} machines`}
            </span>
          )}
        </div>

        <FleetToolbar filters={filters} onChange={setFilters} counts={counts} total={merged?.length ?? 0} />

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {visible.map((m) => (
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

        {merged && merged.length > 0 && visible.length === 0 && (
          <p className="text-sm text-ink-muted">
            No machines match.{" "}
            <button onClick={() => setFilters(DEFAULT_FILTERS)} className="text-series-1 hover:underline">
              Clear filters
            </button>
          </p>
        )}

        {merged?.length === 0 && (
          <p className="text-sm text-ink-muted">
            No machines yet — run <code>python -m app.seed</code> in the backend.
          </p>
        )}
      </section>
    </main>
  );
}

const STATUS_CHIPS: { value: StatusFilter; label: string; icon?: string }[] = [
  { value: "all", label: "All" },
  { value: "critical", label: "Critical", icon: "■" },
  { value: "warning", label: "Warning", icon: "▲" },
  { value: "normal", label: "Healthy", icon: "●" },
  { value: "unknown", label: "No data yet", icon: "○" },
];

const SORTS: { value: SortKey; label: string }[] = [
  { value: "risk", label: "Most at risk" },
  { value: "name", label: "Name" },
  { value: "recent", label: "Recently scored" },
];

const controlClass = "rounded-md border border-border bg-surface px-2 py-1.5 text-sm text-foreground";

function FleetToolbar({
  filters,
  onChange,
  counts,
  total,
}: {
  filters: FleetFilters;
  onChange: (f: FleetFilters) => void;
  counts: Record<HealthStatus, number>;
  total: number;
}) {
  const set = <K extends keyof FleetFilters>(key: K, value: FleetFilters[K]) =>
    onChange({ ...filters, [key]: value });
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        <input
          type="search"
          placeholder="Search machines…"
          aria-label="Search machines"
          value={filters.query}
          onChange={(e) => set("query", e.target.value)}
          className={`${controlClass} min-w-0 flex-1 sm:max-w-xs`}
        />
        <select
          aria-label="Machine type"
          value={filters.type}
          onChange={(e) => set("type", e.target.value as FleetFilters["type"])}
          className={controlClass}
        >
          <option value="all">All types</option>
          <option value="milling">Milling machines</option>
          <option value="turbofan">Turbofan engines</option>
        </select>
        <label className="flex items-center gap-1.5 text-xs text-ink-muted">
          Sort
          <select
            value={filters.sort}
            onChange={(e) => set("sort", e.target.value as SortKey)}
            className={controlClass}
          >
            {SORTS.map((s) => (
              <option key={s.value} value={s.value}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="flex flex-wrap gap-1" role="group" aria-label="Filter by status">
        {STATUS_CHIPS.map((c) => {
          const n = c.value === "all" ? total : counts[c.value];
          const active = filters.status === c.value;
          return (
            <button
              key={c.value}
              onClick={() => set("status", c.value)}
              aria-pressed={active}
              className={`rounded-full border px-2.5 py-1 text-xs ${
                active
                  ? "border-foreground font-medium text-foreground"
                  : "border-border text-ink-secondary hover:text-foreground"
              }`}
            >
              {c.icon && <span aria-hidden>{c.icon} </span>}
              {c.label} <span className="tabular-nums text-ink-muted">{n}</span>
            </button>
          );
        })}
      </div>
    </div>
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
