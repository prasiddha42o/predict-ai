"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { Plan, PlanQuery, PlanRecommendation, PlanRow } from "@/lib/types";
import { HealthBadge } from "@/components/HealthBadge";
import { StatTile } from "@/components/StatTile";

// Icon + label + colour together -- colour never carries the meaning alone.
const RECOMMENDATION: Record<PlanRecommendation, { label: string; icon: string; className: string }> = {
  service_now: { label: "Service now", icon: "■", className: "text-status-critical" },
  monitor: { label: "Monitor", icon: "▲", className: "text-status-serious" },
  no_action: { label: "No action", icon: "●", className: "text-status-good" },
  no_estimate: { label: "No estimate yet", icon: "○", className: "text-ink-muted" },
};

const money = (v: number | null | undefined) =>
  v == null ? "—" : Math.round(v).toLocaleString();

function risk(p: number | null) {
  if (p == null) return "—";
  if (p > 0 && p < 0.001) return "<0.1%";
  return `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
}

function riskBasis(row: PlanRow, horizon: number) {
  return row.machine_type === "milling"
    ? "recent readings"
    : `fails within ${horizon} cycles`;
}

function NumberField({
  label,
  value,
  onCommit,
  min,
  max,
}: {
  label: string;
  value: number;
  onCommit: (v: number) => void;
  min: number;
  max?: number;
}) {
  // The parent keys this field by `value`, so a new value remounts it with a
  // fresh draft rather than syncing state in an effect.
  const [draft, setDraft] = useState(String(value));
  const commit = () => {
    const v = Number(draft);
    if (Number.isFinite(v) && v >= min && (max == null || v <= max) && v !== value) onCommit(v);
    else setDraft(String(value));
  };
  return (
    <label className="flex flex-col gap-1 text-xs text-ink-muted">
      {label}
      <input
        type="number"
        min={min}
        max={max}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && commit()}
        className="w-36 rounded-md border border-border bg-surface px-2 py-1.5 text-sm tabular-nums text-foreground"
      />
    </label>
  );
}

export default function PlannerPage() {
  const [query, setQuery] = useState<PlanQuery>({});
  const [plan, setPlan] = useState<Plan | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = () =>
      api
        .getPlan(query)
        .then((p) => {
          if (!cancelled) {
            setPlan(p);
            setError(null);
          }
        })
        .catch((err) => !cancelled && setError(String(err)));
    load();
    // Risk moves with every reading; the plan needn't move faster than this.
    const interval = setInterval(load, 15_000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [query]);

  return (
    <main className="mx-auto flex max-w-5xl flex-col gap-6 p-6">
      <Link href="/" className="text-sm text-series-1 hover:underline">
        ← Fleet
      </Link>

      <header>
        <h1 className="text-xl font-semibold">Maintenance planner</h1>
        <p className="text-sm text-ink-muted">
          Machines ranked by the expected cost of leaving them running: failure risk × the cost of
          an unplanned failure. Service a machine when that is more than a planned visit costs.
        </p>
      </header>

      {plan && (
        <div className="flex flex-wrap items-end gap-4">
          <NumberField
            key={`f${plan.cost_unplanned_failure}`}
            label="Cost of an unplanned failure"
            value={plan.cost_unplanned_failure}
            min={1}
            onCommit={(v) => setQuery((q) => ({ ...q, failure_cost: v }))}
          />
          <NumberField
            key={`m${plan.cost_planned_maintenance}`}
            label="Cost of a planned visit"
            value={plan.cost_planned_maintenance}
            min={1}
            onCommit={(v) => setQuery((q) => ({ ...q, maintenance_cost: v }))}
          />
          <NumberField
            key={`h${plan.horizon_cycles}`}
            label="Engine horizon (cycles)"
            value={plan.horizon_cycles}
            min={1}
            max={125}
            onCommit={(v) => setQuery((q) => ({ ...q, horizon_cycles: v }))}
          />
          {Object.keys(query).length > 0 && (
            <button
              onClick={() => setQuery({})}
              className="pb-2 text-sm text-series-1 hover:underline"
            >
              Reset to defaults
            </button>
          )}
        </div>
      )}

      {error && (
        <p className="rounded-lg border border-status-critical/30 bg-surface p-3 text-sm text-status-critical">
          {error}
        </p>
      )}

      {plan && (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatTile
              label="Service now"
              value={plan.machines_to_service}
              tone={plan.machines_to_service > 0 ? "critical" : "good"}
            />
            <StatTile
              label="Expected saving if serviced"
              value={money(plan.expected_saving_if_serviced)}
            />
            <StatTile
              label="Fleet expected failure cost"
              value={money(plan.expected_failure_cost_total)}
            />
            <StatTile
              label="Break-even risk"
              value={risk(plan.break_even_probability)}
              detail="planned visit ÷ failure cost"
            />
          </div>

          <div className="overflow-x-auto rounded-lg border border-border bg-surface">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-ink-muted">
                  <th className="px-3 py-2 font-medium">#</th>
                  <th className="px-3 py-2 font-medium">Machine</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                  <th className="px-3 py-2 text-right font-medium">Failure risk</th>
                  <th className="px-3 py-2 text-right font-medium">Expected cost</th>
                  <th className="px-3 py-2 font-medium">Recommendation</th>
                  <th className="px-3 py-2 text-right font-medium">Open alerts</th>
                  <th className="px-3 py-2 font-medium">Last serviced</th>
                </tr>
              </thead>
              <tbody>
                {plan.rows.map((row, i) => {
                  const rec = RECOMMENDATION[row.recommendation];
                  return (
                    <tr key={row.machine_id} className="border-b border-border last:border-0">
                      <td className="px-3 py-2 tabular-nums text-ink-muted">{i + 1}</td>
                      <td className="px-3 py-2">
                        <Link href={`/machines/${row.machine_id}`} className="font-medium hover:underline">
                          {row.machine_name}
                        </Link>
                        <div className="text-xs text-ink-muted">
                          {row.machine_type === "milling" ? "Milling machine" : "Turbofan engine"}
                          {row.rul_cycles != null && ` · ${row.rul_cycles.toFixed(0)} cycles left`}
                        </div>
                      </td>
                      <td className="px-3 py-2">
                        <HealthBadge status={row.status} />
                      </td>
                      <td className="px-3 py-2 text-right">
                        <div className="tabular-nums">{risk(row.failure_probability)}</div>
                        <div className="text-xs text-ink-muted">{riskBasis(row, plan.horizon_cycles)}</div>
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">
                        {money(row.expected_failure_cost)}
                      </td>
                      <td className="px-3 py-2">
                        <span className={`whitespace-nowrap text-xs font-medium ${rec.className}`}>
                          <span aria-hidden>{rec.icon}</span> {rec.label}
                        </span>
                        {row.recommendation === "service_now" && row.net_saving_if_serviced != null && (
                          <div className="text-xs text-ink-muted">
                            saves ~{money(row.net_saving_if_serviced)}
                          </div>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums">{row.open_alerts || "—"}</td>
                      <td className="px-3 py-2 whitespace-nowrap tabular-nums text-ink-secondary">
                        {row.last_maintenance_date ?? "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <p className="text-xs text-ink-muted">
            Costs are in the same units as the maintenance log. Defaults keep the 50 : 1 ratio the
            failure model&apos;s alert threshold was tuned with; set COST_UNPLANNED_FAILURE and
            COST_PLANNED_MAINTENANCE on the backend to your real numbers.{" "}
            {plan.calibrated
              ? "Milling risk is calibrated to observed failure rates."
              : "Milling risk is the model's raw score (no calibration file found) and runs high at low risk."}{" "}
            Engine risk comes from the remaining-life estimate and its 80% range.
          </p>
        </>
      )}
    </main>
  );
}
