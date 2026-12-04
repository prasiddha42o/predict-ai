// Fleet list search, filters and sorting -- pure functions, so the
// dashboard's list logic is testable without rendering anything.

import type { HealthStatus, MachineSummary, MachineType } from "./types";

export type StatusFilter = "all" | HealthStatus;
export type SortKey = "risk" | "name" | "recent";

export interface FleetFilters {
  query: string;
  type: "all" | MachineType;
  status: StatusFilter;
  sort: SortKey;
}

export const DEFAULT_FILTERS: FleetFilters = { query: "", type: "all", status: "all", sort: "risk" };

// Never-scored machines (null) count as "unknown": neither is known healthy.
export const statusOf = (m: MachineSummary): HealthStatus => m.latest_status ?? "unknown";

const SEVERITY: Record<HealthStatus, number> = { critical: 3, warning: 2, unknown: 1, normal: 0 };

// "Natural" name order: Machine #2 before Machine #10.
const byName = (a: MachineSummary, b: MachineSummary) =>
  a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });

/**
 * Most at risk first: by status, then within a status by the machine's own
 * risk signal -- higher failure probability (milling) or fewer cycles left
 * (turbofan) -- then by name. The two signals aren't on one scale, so each
 * only ranks machines of its own type against each other.
 */
function byRisk(a: MachineSummary, b: MachineSummary): number {
  const s = SEVERITY[statusOf(b)] - SEVERITY[statusOf(a)];
  if (s !== 0) return s;
  if (a.machine_type === b.machine_type) {
    if (a.machine_type === "milling") {
      const d = (b.latest_failure_probability ?? -1) - (a.latest_failure_probability ?? -1);
      if (d !== 0) return d;
    } else {
      const d = (a.latest_rul_cycles ?? Infinity) - (b.latest_rul_cycles ?? Infinity);
      if (d !== 0 && Number.isFinite(d)) return d;
    }
  }
  return byName(a, b);
}

function byRecent(a: MachineSummary, b: MachineSummary): number {
  const ta = a.latest_prediction_ts ? Date.parse(a.latest_prediction_ts) : -Infinity;
  const tb = b.latest_prediction_ts ? Date.parse(b.latest_prediction_ts) : -Infinity;
  return tb === ta ? byName(a, b) : tb - ta;
}

export function applyFleetFilters(machines: MachineSummary[], f: FleetFilters): MachineSummary[] {
  const q = f.query.trim().toLowerCase();
  const out = machines.filter(
    (m) =>
      (f.type === "all" || m.machine_type === f.type) &&
      (f.status === "all" || statusOf(m) === f.status) &&
      (q === "" ||
        m.name.toLowerCase().includes(q) ||
        String(m.id) === q ||
        (m.quality_type != null && `type ${m.quality_type}`.toLowerCase() === q))
  );
  const compare = f.sort === "name" ? byName : f.sort === "recent" ? byRecent : byRisk;
  return out.sort(compare);
}
