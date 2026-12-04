"use client";

import { useEffect, useState, type ReactNode } from "react";
import { api } from "@/lib/api";
import type {
  MillingReadingInput,
  PlanRecommendation,
  ScenarioScore,
  WhatIfInput,
  WhatIfResult,
} from "@/lib/types";
import { HealthBadge } from "./HealthBadge";
import { DriversPanel } from "./DriversPanel";

// Slider bounds are physical, a little wider than the data; `trained` is the
// range AI4I actually covers -- outside it the models are extrapolating, and
// the panel says so rather than letting a confident number speak for itself.
const MILLING_FIELDS: {
  key: keyof MillingReadingInput;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  trained: [number, number];
}[] = [
  { key: "air_temp_k", label: "Air temperature", unit: "K", min: 290, max: 310, step: 0.1, trained: [295.3, 304.5] },
  { key: "process_temp_k", label: "Process temperature", unit: "K", min: 300, max: 320, step: 0.1, trained: [305.7, 313.8] },
  { key: "rotational_speed_rpm", label: "Rotational speed", unit: "rpm", min: 1000, max: 3000, step: 10, trained: [1168, 2886] },
  { key: "torque_nm", label: "Torque", unit: "Nm", min: 0, max: 100, step: 0.5, trained: [3.8, 76.6] },
  { key: "tool_wear_min", label: "Tool wear", unit: "min", min: 0, max: 300, step: 1, trained: [0, 253] },
];

const TYPICAL_MILLING: MillingReadingInput = {
  air_temp_k: 300,
  process_temp_k: 310,
  rotational_speed_rpm: 1500,
  torque_nm: 40,
  tool_wear_min: 100,
};

const RECOMMENDATION: Record<PlanRecommendation, { label: string; icon: string; className: string }> = {
  service_now: { label: "Service now", icon: "■", className: "text-status-critical" },
  monitor: { label: "Monitor", icon: "▲", className: "text-status-serious" },
  no_action: { label: "No action", icon: "●", className: "text-status-good" },
  no_estimate: { label: "No estimate", icon: "○", className: "text-ink-muted" },
};

function risk(p: number | null | undefined) {
  if (p == null) return "—";
  if (p > 0 && p < 0.001) return "<0.1%";
  return `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
}

const money = (v: number | null | undefined) => (v == null ? "—" : Math.round(v).toLocaleString());

function rul(s: ScenarioScore) {
  if (s.rul_cycles == null) return "—";
  const e = s.explanation;
  const range = e?.rul_low != null && e.rul_high != null ? ` (${e.rul_low.toFixed(0)}–${e.rul_high.toFixed(0)})` : "";
  return `${s.rul_cycles.toFixed(0)} cycles${range}`;
}

function millingInputs(reading: Record<string, number | string> | undefined): MillingReadingInput {
  if (!reading) return TYPICAL_MILLING;
  const out = { ...TYPICAL_MILLING };
  for (const f of MILLING_FIELDS) {
    const v = reading[f.key];
    if (typeof v === "number") out[f.key] = v;
  }
  return out;
}

function Comparison({ result, horizonNote }: { result: WhatIfResult; horizonNote: string }) {
  const { baseline, scenario } = result;
  const isTurbofan = result.machine_type === "turbofan";
  const rows: { label: string; render: (s: ScenarioScore) => ReactNode }[] = [
    { label: "Status", render: (s) => <HealthBadge status={s.status} /> },
    ...(isTurbofan ? [{ label: "Remaining life (80% range)", render: rul }] : []),
    { label: isTurbofan ? horizonNote : "Failure risk (calibrated)", render: (s) => risk(s.failure_risk) },
    { label: "Expected failure cost", render: (s) => money(s.expected_failure_cost) },
    {
      label: "Planner says",
      render: (s) => {
        const r = RECOMMENDATION[s.recommendation];
        return (
          <span className={`whitespace-nowrap text-xs font-medium ${r.className}`}>
            <span aria-hidden>{r.icon}</span> {r.label}
          </span>
        );
      },
    },
  ];
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="text-left text-ink-muted">
          <th className="py-1.5 font-medium" />
          <th className="py-1.5 font-medium">Now</th>
          <th className="py-1.5 font-medium">What-if</th>
        </tr>
      </thead>
      <tbody className="tabular-nums">
        {rows.map((row) => (
          <tr key={row.label} className="border-t border-border">
            <td className="py-1.5 pr-3 text-ink-secondary">{row.label}</td>
            <td className="py-1.5 pr-3">{baseline ? row.render(baseline) : "—"}</td>
            <td className="py-1.5 font-medium">{row.render(scenario)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/**
 * "What if?" -- move sensor values and see the risk change, scored by the
 * same models and rules as a real reading, with nothing stored.
 */
export function WhatIfPanel({
  machineId,
  machineType,
  latestReading,
}: {
  machineId: number;
  machineType: "milling" | "turbofan";
  latestReading?: Record<string, number | string>;
}) {
  const [reading, setReading] = useState<MillingReadingInput>(() => millingInputs(latestReading));
  const [offsets, setOffsets] = useState<Record<string, number>>({});
  const [result, setResult] = useState<WhatIfResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const body: WhatIfInput = machineType === "milling" ? { reading } : { offsets_sd: offsets };
  const bodyKey = JSON.stringify(body);

  useEffect(() => {
    // Debounced, and a newer request cancels the older one: dragging a
    // slider must not leave the panel showing a stale answer.
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api
        .whatIf(machineId, JSON.parse(bodyKey) as WhatIfInput, controller.signal)
        .then((r) => {
          setResult(r);
          setError(null);
        })
        .catch((err) => {
          if (controller.signal.aborted) return;
          const msg = err instanceof Error ? err.message : String(err);
          setError(msg.includes("-> 409") ? "This engine needs 30 cycles of history before a what-if." : msg);
        });
    }, 250);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [machineId, bodyKey]);

  const outsideTraining =
    machineType === "milling"
      ? MILLING_FIELDS.filter((f) => reading[f.key] < f.trained[0] || reading[f.key] > f.trained[1])
      : [];

  const horizonNote = result?.scenario.risk_basis.match(/within_(\d+)/)
    ? `Fails within ${result.scenario.risk_basis.match(/within_(\d+)/)![1]} cycles`
    : "Failure risk";

  const changed =
    machineType === "milling"
      ? JSON.stringify(reading) !== JSON.stringify(millingInputs(latestReading))
      : Object.values(offsets).some((v) => v !== 0);

  return (
    <section className="flex flex-col gap-3 rounded-lg border border-border bg-surface p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-medium">What if?</h2>
          <p className="text-xs text-ink-muted">
            {machineType === "milling"
              ? "Change the readings and see how the risk moves. Nothing is saved and no alert is raised."
              : "Shift sensors across the engine's last 30 cycles, in training standard deviations (sd), and see the remaining-life estimate move. Nothing is saved."}
          </p>
        </div>
        {changed && (
          <button
            onClick={() =>
              machineType === "milling" ? setReading(millingInputs(latestReading)) : setOffsets({})
            }
            className="shrink-0 rounded-md border border-border px-2.5 py-1 text-xs font-medium hover:bg-background"
          >
            Reset to current
          </button>
        )}
      </div>

      <div className="grid grid-cols-1 gap-x-6 gap-y-3 sm:grid-cols-2">
        {machineType === "milling"
          ? MILLING_FIELDS.map((f) => (
              <label key={f.key} className="flex flex-col gap-1 text-xs">
                <span className="flex justify-between text-ink-secondary">
                  {f.label}
                  <span className="tabular-nums text-foreground">
                    {reading[f.key].toFixed(f.step < 1 ? 1 : 0)} {f.unit}
                  </span>
                </span>
                <input
                  type="range"
                  min={f.min}
                  max={f.max}
                  step={f.step}
                  value={reading[f.key]}
                  onChange={(e) => setReading((r) => ({ ...r, [f.key]: Number(e.target.value) }))}
                  className="accent-series-1"
                />
              </label>
            ))
          : result?.adjustable.map((s) => {
              const v = offsets[s.name] ?? 0;
              return (
                <label key={s.name} className="flex flex-col gap-1 text-xs">
                  <span className="flex justify-between text-ink-secondary">
                    {s.name.replace("_", " ")}
                    <span className="tabular-nums text-foreground">
                      {v > 0 ? "+" : ""}
                      {v.toFixed(2)} sd · {(s.value + v * s.sd).toFixed(2)}
                    </span>
                  </span>
                  <input
                    type="range"
                    min={-3}
                    max={3}
                    step={0.25}
                    value={v}
                    onChange={(e) => setOffsets((o) => ({ ...o, [s.name]: Number(e.target.value) }))}
                    className="accent-series-1"
                  />
                </label>
              );
            })}
      </div>

      {outsideTraining.length > 0 && (
        <p className="text-xs text-status-serious">
          ▲ Outside the range the models were trained on:{" "}
          {outsideTraining.map((f) => f.label.toLowerCase()).join(", ")}. Treat the result as a rough
          extrapolation.
        </p>
      )}

      {error && <p className="text-sm text-status-critical">{error}</p>}

      {result && (
        <>
          <Comparison result={result} horizonNote={horizonNote} />
          {/* Unchanged, this would repeat the page's own drivers panel. */}
          {machineType === "milling" && changed && result.scenario.explanation && (
            <DriversPanel explanation={result.scenario.explanation} />
          )}
        </>
      )}
    </section>
  );
}
