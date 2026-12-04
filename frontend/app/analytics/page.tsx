"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { AlertKind, Analytics, MachineValue } from "@/lib/types";
import { StackedBarChart } from "@/components/StackedBarChart";
import { StatTile } from "@/components/StatTile";

const WINDOWS = [30, 90, 365];

const KIND_LABEL: Record<AlertKind, string> = {
  failure_probability: "Failure risk",
  anomaly_score: "Anomaly",
  rul: "Remaining life",
};

const pct = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const money = (v: number) => Math.round(v).toLocaleString();

function minutes(v: number | null) {
  if (v == null) return "—";
  if (v < 1) return "<1 min";
  if (v < 120) return `${Math.round(v)} min`;
  return `${(v / 60).toFixed(1)} h`;
}

const shortDay = (d: string) =>
  new Date(`${d}T00:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });
const shortMonth = (m: string) =>
  new Date(`${m}-01T00:00:00Z`).toLocaleDateString(undefined, { month: "short", year: "2-digit", timeZone: "UTC" });

function TopList({ title, items, format }: { title: string; items: MachineValue[]; format: (v: number) => string }) {
  return (
    <div className="rounded-lg border border-border bg-surface p-3">
      <h3 className="mb-2 text-sm font-medium">{title}</h3>
      {items.length === 0 ? (
        <p className="text-sm text-ink-muted">Nothing in this window.</p>
      ) : (
        <ol className="flex flex-col gap-1 text-sm">
          {items.map((m) => (
            <li key={m.machine_id} className="flex justify-between gap-3">
              <Link href={`/machines/${m.machine_id}`} className="hover:underline">
                {m.machine_name}
              </Link>
              <span className="tabular-nums text-ink-secondary">{format(m.value)}</span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

export default function AnalyticsPage() {
  const [days, setDays] = useState(90);
  const [data, setData] = useState<Analytics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .getAnalytics(days)
      .then((d) => {
        if (!cancelled) {
          setData(d);
          setError(null);
        }
      })
      .catch((err) => !cancelled && setError(String(err)));
    return () => {
      cancelled = true;
    };
  }, [days]);

  const a = data?.alerts;
  const m = data?.maintenance;
  const resolved = a?.by_kind.reduce((n, k) => n + k.resolved, 0) ?? 0;
  const resolvedUnacked = a?.by_kind.reduce((n, k) => n + k.resolved_unacknowledged, 0) ?? 0;

  return (
    <main className="mx-auto flex max-w-5xl flex-col gap-6 p-6">
      <Link href="/" className="text-sm text-series-1 hover:underline">
        ← Fleet
      </Link>

      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Analytics</h1>
          <p className="text-sm text-ink-muted">What happened to alerts, and what maintenance cost.</p>
        </div>
        <div className="flex gap-1" role="group" aria-label="Time window">
          {WINDOWS.map((w) => (
            <button
              key={w}
              onClick={() => setDays(w)}
              aria-pressed={days === w}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium ${
                days === w
                  ? "border-foreground text-foreground"
                  : "border-border text-ink-muted hover:text-foreground"
              }`}
            >
              {w} days
            </button>
          ))}
        </div>
      </header>

      {error && (
        <p className="rounded-lg border border-status-critical/30 bg-surface p-3 text-sm text-status-critical">
          {error}
        </p>
      )}

      {a && m && (
        <>
          <section className="flex flex-col gap-3">
            <h2 className="text-sm font-medium text-ink-secondary">Alert outcomes</h2>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <StatTile label="Alerts raised" value={a.total} />
              <StatTile label="Still open" value={a.open} tone={a.open > 0 ? "warning" : "default"} />
              <StatTile label="Cleared" value={resolved} />
              <StatTile
                label="Cleared before anyone looked"
                value={resolved ? pct(resolvedUnacked / resolved) : "—"}
                detail="high = alerts nobody needed to act on"
              />
            </div>

            <StackedBarChart
              title="Alerts raised per day"
              data={a.daily}
              xKey="day"
              formatX={shortDay}
              series={[
                { key: "warning", label: "Warning", color: "var(--status-warning)", icon: "▲" },
                { key: "critical", label: "Critical", color: "var(--status-critical)", icon: "■" },
              ]}
            />

            <div className="overflow-x-auto rounded-lg border border-border bg-surface">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-ink-muted">
                    <th className="px-3 py-2 font-medium">Kind</th>
                    <th className="px-3 py-2 text-right font-medium">Raised</th>
                    <th className="px-3 py-2 text-right font-medium">Needs attention</th>
                    <th className="px-3 py-2 text-right font-medium">Acknowledged</th>
                    <th className="px-3 py-2 text-right font-medium">Cleared</th>
                    <th className="px-3 py-2 text-right font-medium">Cleared unseen</th>
                    <th className="px-3 py-2 text-right font-medium">Time to acknowledge</th>
                    <th className="px-3 py-2 text-right font-medium">Time to clear</th>
                  </tr>
                </thead>
                <tbody className="tabular-nums">
                  {a.by_kind.map((k) => (
                    <tr key={k.kind} className="border-b border-border last:border-0">
                      <td className="px-3 py-2">{KIND_LABEL[k.kind]}</td>
                      <td className="px-3 py-2 text-right">{k.raised}</td>
                      <td className="px-3 py-2 text-right">{k.active}</td>
                      <td className="px-3 py-2 text-right">{k.acknowledged}</td>
                      <td className="px-3 py-2 text-right">{k.resolved}</td>
                      <td className="px-3 py-2 text-right">
                        {k.resolved ? pct(k.resolved_unacknowledged / k.resolved) : "—"}
                      </td>
                      <td className="px-3 py-2 text-right">{minutes(k.median_minutes_to_acknowledge)}</td>
                      <td className="px-3 py-2 text-right">{minutes(k.median_minutes_to_resolve)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-xs text-ink-muted">
              Times are medians. &quot;Time to clear&quot; runs from the alert&apos;s latest severity:
              an escalation restarts it.
            </p>
          </section>

          <section className="flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-medium text-ink-secondary">Maintenance cost</h2>
              <Link href="/maintenance" className="text-sm text-series-1 hover:underline">
                Maintenance log →
              </Link>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <StatTile label="Total cost" value={money(m.total_cost)} />
              <StatTile label="Jobs" value={m.records} />
              <StatTile label="Median job" value={m.median_cost == null ? "—" : money(m.median_cost)} />
              <StatTile
                label="Followed an alert"
                value={pct(m.followed_alert_share)}
                detail={`alert on that machine within ${m.alert_lead_days} days before`}
              />
            </div>

            {m.monthly.length > 0 ? (
              <StackedBarChart
                title="Maintenance cost per month"
                data={m.monthly}
                xKey="month"
                formatX={shortMonth}
                formatValue={money}
                series={[
                  { key: "milling", label: "Milling", color: "var(--series-1)" },
                  { key: "turbofan", label: "Turbofan", color: "var(--series-2)" },
                ]}
              />
            ) : (
              <p className="rounded-lg border border-border bg-surface p-4 text-sm text-ink-muted">
                No maintenance logged in this window.
              </p>
            )}
          </section>

          <section className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <TopList title="Most alerts" items={a.top_machines} format={(v) => String(v)} />
            <TopList title="Highest maintenance cost" items={m.top_machines_by_cost} format={money} />
          </section>
        </>
      )}
    </main>
  );
}
