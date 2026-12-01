"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { DriftReport, DriftSection, DriftStatus, PredictionSignal } from "@/lib/types";

const WINDOWS = [1, 6, 24];

// Icon + label + colour together -- colour never carries the meaning alone.
const STATUS: Record<DriftStatus, { label: string; icon: string; className: string }> = {
  stable: { label: "Stable", icon: "●", className: "text-status-good" },
  moderate: { label: "Moderate", icon: "◆", className: "text-status-warning" },
  shifted: { label: "Shifted", icon: "▲", className: "text-status-serious" },
  out_of_range: { label: "Out of range", icon: "■", className: "text-status-critical" },
  insufficient_data: { label: "Not enough data", icon: "○", className: "text-ink-muted" },
};

function StatusLabel({ status }: { status: DriftStatus }) {
  const s = STATUS[status];
  return (
    <span className={`whitespace-nowrap text-xs font-medium ${s.className}`}>
      <span aria-hidden>{s.icon}</span> {s.label}
    </span>
  );
}

const pct = (v: number | null | undefined, digits = 1) =>
  v == null ? "—" : `${(v * 100).toFixed(digits)}%`;
const num = (v: number | null | undefined, digits = 2) => (v == null ? "—" : v.toFixed(digits));

export default function MonitoringPage() {
  const [hours, setHours] = useState(1);
  const [report, setReport] = useState<DriftReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = () =>
      api
        .getDrift(hours)
        .then((r) => {
          if (!cancelled) {
            setReport(r);
            setError(null);
          }
        })
        .catch((err) => !cancelled && setError(String(err)));
    load();
    const interval = setInterval(load, 30_000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [hours]);

  return (
    <main className="mx-auto flex max-w-4xl flex-col gap-6 p-6">
      <Link href="/" className="text-sm text-series-1 hover:underline">
        ← Fleet
      </Link>

      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Model monitoring</h1>
          <p className="text-sm text-ink-muted">
            Are the readings the models score still like the data they were trained on?
          </p>
        </div>
        <div className="flex items-center gap-1 text-sm" role="group" aria-label="Time window">
          {WINDOWS.map((h) => (
            <button
              key={h}
              onClick={() => setHours(h)}
              aria-pressed={hours === h}
              className={`rounded-md border border-border px-2.5 py-1 ${
                hours === h ? "bg-foreground text-background" : "hover:bg-surface"
              }`}
            >
              {h}h
            </button>
          ))}
        </div>
      </header>

      {error && <p className="text-sm text-status-critical">{error}</p>}
      {!report && !error && <p className="text-sm text-ink-muted">Loading…</p>}

      {report && (
        <>
          <p className="text-xs text-ink-muted">
            Fleet-wide, last {report.window_hours}h. PSI above {report.thresholds.psi_shifted} means
            the distribution has shifted; &quot;out of range&quot; means more than{" "}
            {pct(report.thresholds.out_of_range_alert, 0)} of readings fall outside the range the
            model was trained on, so it is extrapolating. KS is the largest gap between the two
            distributions (0 = identical).
          </p>
          <Section title="Milling machines" section={report.milling} />
          <Section title="Turbofan engines" section={report.turbofan} />
        </>
      )}
    </main>
  );
}

function Section({ title, section }: { title: string; section: DriftSection }) {
  return (
    <section className="flex flex-col gap-3 rounded-lg border border-border bg-surface p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-medium">{title}</h2>
        <div className="flex items-center gap-3 text-xs text-ink-muted">
          <span>
            {section.n_readings.toLocaleString()} readings vs {section.reference}
          </span>
          <StatusLabel status={section.status} />
        </div>
      </div>

      {section.predictions && (
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <Signal
            label="Mean failure probability"
            signal={section.predictions.mean_failure_probability}
            expected={
              section.predictions.mean_failure_probability.expected_range
                ? `expected ${pct(section.predictions.mean_failure_probability.expected_range[0], 0)}–${pct(section.predictions.mean_failure_probability.expected_range[1], 0)}`
                : ""
            }
          />
          <Signal
            label="Anomaly rate"
            signal={section.predictions.anomaly_rate}
            expected={`alert above ${pct(section.predictions.anomaly_rate.alert_above, 0)}`}
          />
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left text-xs text-ink-muted">
              <th className="py-1.5 pr-3 font-medium">Feature</th>
              <th className="py-1.5 pr-3 font-medium">Status</th>
              <th className="py-1.5 pr-3 text-right font-medium">PSI</th>
              <th className="py-1.5 pr-3 text-right font-medium">KS</th>
              <th className="py-1.5 pr-3 text-right font-medium">Out of range</th>
              <th className="py-1.5 text-right font-medium">Mean (train)</th>
            </tr>
          </thead>
          <tbody>
            {section.features.map((f) => (
              <tr key={f.feature} className="border-b border-border last:border-0">
                <td className="py-1.5 pr-3 font-mono text-xs">{f.feature}</td>
                <td className="py-1.5 pr-3">
                  <StatusLabel status={f.status} />
                </td>
                <td className="py-1.5 pr-3 text-right tabular-nums">{num(f.psi)}</td>
                <td className="py-1.5 pr-3 text-right tabular-nums">{num(f.ks)}</td>
                <td className="py-1.5 pr-3 text-right tabular-nums">{pct(f.out_of_range)}</td>
                <td className="py-1.5 text-right tabular-nums text-ink-secondary">
                  {f.mean == null ? "—" : `${num(f.mean, 1)} (${num(f.ref_mean, 1)})`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Signal({ label, signal, expected }: { label: string; signal: PredictionSignal; expected: string }) {
  return (
    <div className="rounded-md border border-border px-3 py-2">
      <div className="flex items-center justify-between">
        <span className="text-xs text-ink-muted">{label}</span>
        <StatusLabel status={signal.status} />
      </div>
      <div className="mt-0.5 text-lg font-semibold tabular-nums">{pct(signal.value)}</div>
      <div className="text-xs text-ink-muted">
        {expected} · validation {pct(signal.reference)}
      </div>
    </div>
  );
}
