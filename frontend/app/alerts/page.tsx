"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type {
  Alert,
  AlertKind,
  AlertQuery,
  AlertSeverity,
  AlertState,
  MachineSummary,
} from "@/lib/types";
import { useLiveFeed } from "@/lib/useLiveFeed";
import { AlertsPanel } from "@/components/AlertsPanel";

const PAGE_SIZE = 50;

const STATE_OPTIONS: { value: AlertState | "open" | ""; label: string }[] = [
  { value: "", label: "Any state" },
  { value: "open", label: "Open (not resolved)" },
  { value: "active", label: "Needs attention" },
  { value: "acknowledged", label: "Acknowledged" },
  { value: "resolved", label: "Resolved" },
];
const SEVERITY_OPTIONS: { value: AlertSeverity | ""; label: string }[] = [
  { value: "", label: "Any severity" },
  { value: "critical", label: "Critical" },
  { value: "warning", label: "Warning" },
];
const KIND_OPTIONS: { value: AlertKind | ""; label: string }[] = [
  { value: "", label: "Any kind" },
  { value: "failure_probability", label: "Failure risk" },
  { value: "anomaly_score", label: "Anomaly" },
  { value: "rul", label: "Remaining life" },
];

interface Filters {
  state: AlertState | "open" | "";
  severity: AlertSeverity | "";
  kind: AlertKind | "";
  machineId: string;
}

const NO_FILTERS: Filters = { state: "", severity: "", kind: "", machineId: "" };

function toQuery(f: Filters, page: number): AlertQuery {
  return {
    state: f.state || undefined,
    severity: f.severity || undefined,
    kind: f.kind || undefined,
    machine_id: f.machineId ? Number(f.machineId) : undefined,
    limit: PAGE_SIZE,
    offset: page * PAGE_SIZE,
  };
}

const selectClass =
  "rounded-md border border-border bg-surface px-2 py-1.5 text-sm text-foreground";

export default function AlertHistoryPage() {
  const [filters, setFilters] = useState<Filters>(NO_FILTERS);
  const [page, setPage] = useState(0);
  const [alerts, setAlerts] = useState<Alert[] | null>(null);
  const [total, setTotal] = useState(0);
  const [machines, setMachines] = useState<MachineSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  const request = useRef(0);
  const load = useCallback(() => {
    // Only the latest request may update the list: filters can change
    // faster than responses arrive.
    const id = ++request.current;
    api
      .listAlerts(toQuery(filters, page))
      .then((res) => {
        if (id !== request.current) return;
        setAlerts(res.items);
        setTotal(res.total);
        setError(null);
      })
      .catch((err) => id === request.current && setError(String(err)));
  }, [filters, page]);

  useEffect(load, [load]);
  const loadRef = useRef(load);
  useEffect(() => {
    loadRef.current = load;
  }, [load]);

  useEffect(() => {
    api.listMachines().then(setMachines).catch(() => {});
  }, []);

  // Any alert change can move rows in or out of the current filter, so
  // reload the page rather than patching it -- at most once per second.
  const pending = useRef<ReturnType<typeof setTimeout> | null>(null);
  const onAlert = useCallback(() => {
    if (pending.current) return;
    pending.current = setTimeout(() => {
      pending.current = null;
      loadRef.current(); // the current filters, not the ones at scheduling time
    }, 1000);
  }, []);
  useEffect(() => () => {
    if (pending.current) clearTimeout(pending.current);
  }, []);
  const { connected } = useLiveFeed(onAlert);

  function update<K extends keyof Filters>(key: K, value: Filters[K]) {
    setFilters((f) => ({ ...f, [key]: value }));
    setPage(0);
  }

  async function handleAcknowledge(id: number) {
    try {
      await api.acknowledgeAlert(id);
      load();
    } catch (err) {
      setError(`Could not acknowledge alert: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const filtered = JSON.stringify(filters) !== JSON.stringify(NO_FILTERS);

  return (
    <main className="mx-auto flex max-w-5xl flex-col gap-6 p-6">
      <Link href="/" className="text-sm text-series-1 hover:underline">
        ← Fleet
      </Link>

      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold">Alert history</h1>
          <p className="text-sm text-ink-muted">
            Every alert raised, including ones that cleared on their own. An alert stays open
            until its machine reads clear for several readings in a row.
          </p>
        </div>
        <span className="flex items-center gap-1.5 text-xs text-ink-muted">
          <span
            className={`h-2 w-2 rounded-full ${connected ? "bg-status-good" : "bg-status-critical"}`}
            aria-hidden
          />
          {connected ? "Live" : "Reconnecting…"}
        </span>
      </header>

      <div className="flex flex-wrap items-center gap-2">
        <select
          aria-label="State"
          className={selectClass}
          value={filters.state}
          onChange={(e) => update("state", e.target.value as Filters["state"])}
        >
          {STATE_OPTIONS.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        <select
          aria-label="Severity"
          className={selectClass}
          value={filters.severity}
          onChange={(e) => update("severity", e.target.value as Filters["severity"])}
        >
          {SEVERITY_OPTIONS.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        <select
          aria-label="Kind"
          className={selectClass}
          value={filters.kind}
          onChange={(e) => update("kind", e.target.value as Filters["kind"])}
        >
          {KIND_OPTIONS.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        <select
          aria-label="Machine"
          className={selectClass}
          value={filters.machineId}
          onChange={(e) => update("machineId", e.target.value)}
        >
          <option value="">All machines</option>
          {machines.map((m) => (
            <option key={m.id} value={String(m.id)}>
              {m.name}
            </option>
          ))}
        </select>
        {filtered && (
          <button
            onClick={() => {
              setFilters(NO_FILTERS);
              setPage(0);
            }}
            className="text-sm text-series-1 hover:underline"
          >
            Clear filters
          </button>
        )}
        <span className="ml-auto text-sm tabular-nums text-ink-muted">
          {alerts == null ? "Loading…" : `${total} alert${total === 1 ? "" : "s"}`}
        </span>
      </div>

      {error && (
        <p className="rounded-lg border border-status-critical/30 bg-surface p-3 text-sm text-status-critical">
          {error}
        </p>
      )}

      {alerts && (
        <AlertsPanel
          alerts={alerts}
          onAcknowledge={handleAcknowledge}
          emptyText={filtered ? "No alerts match these filters." : "No alerts yet."}
        />
      )}

      {pages > 1 && (
        <nav className="flex items-center justify-center gap-3 text-sm" aria-label="Pages">
          <button
            disabled={page === 0}
            onClick={() => setPage((p) => p - 1)}
            className="rounded-md border border-border px-2.5 py-1 disabled:opacity-40"
          >
            ← Newer
          </button>
          <span className="tabular-nums text-ink-muted">
            Page {page + 1} of {pages}
          </span>
          <button
            disabled={page + 1 >= pages}
            onClick={() => setPage((p) => p + 1)}
            className="rounded-md border border-border px-2.5 py-1 disabled:opacity-40"
          >
            Older →
          </button>
        </nav>
      )}
    </main>
  );
}
