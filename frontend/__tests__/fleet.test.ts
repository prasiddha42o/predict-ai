import { describe, expect, it } from "vitest";
import { applyFleetFilters, DEFAULT_FILTERS, statusOf } from "@/lib/fleet";
import type { MachineSummary } from "@/lib/types";

function machine(p: Partial<MachineSummary> & { id: number; name: string }): MachineSummary {
  return {
    machine_type: "milling",
    quality_type: "L",
    created_at: "2026-01-01T00:00:00Z",
    latest_status: "normal",
    latest_failure_probability: null,
    latest_anomaly_score: null,
    latest_rul_cycles: null,
    latest_prediction_ts: null,
    ...p,
  } as MachineSummary;
}

const fleet = [
  machine({ id: 1, name: "Machine #10", latest_failure_probability: 0.02 }),
  machine({ id: 2, name: "Machine #2", latest_status: "critical", latest_failure_probability: 0.6 }),
  machine({ id: 3, name: "Machine #3", latest_status: "critical", latest_failure_probability: 0.9 }),
  machine({ id: 4, name: "Engine #1", machine_type: "turbofan", quality_type: null, latest_status: "warning", latest_rul_cycles: 40 }),
  machine({ id: 5, name: "Engine #2", machine_type: "turbofan", quality_type: null, latest_status: "warning", latest_rul_cycles: 25 }),
  machine({ id: 6, name: "Machine #6", latest_status: null }),
];

const names = (ms: MachineSummary[]) => ms.map((m) => m.name);

describe("applyFleetFilters", () => {
  it("puts the most at-risk machines first, within type by their own signal", () => {
    expect(names(applyFleetFilters(fleet, DEFAULT_FILTERS))).toEqual([
      "Machine #3", // critical, 90%
      "Machine #2", // critical, 60%
      "Engine #2", // warning, 25 cycles left
      "Engine #1", // warning, 40 cycles left
      "Machine #6", // never scored counts as unknown, above normal
      "Machine #10",
    ]);
  });

  it("sorts names naturally", () => {
    const sorted = names(applyFleetFilters(fleet, { ...DEFAULT_FILTERS, sort: "name" }));
    expect(sorted.indexOf("Machine #2")).toBeLessThan(sorted.indexOf("Machine #10"));
  });

  it("filters by search, type and status together", () => {
    expect(names(applyFleetFilters(fleet, { ...DEFAULT_FILTERS, query: "engine" }))).toEqual([
      "Engine #2",
      "Engine #1",
    ]);
    expect(applyFleetFilters(fleet, { ...DEFAULT_FILTERS, type: "turbofan", status: "critical" })).toEqual([]);
    expect(names(applyFleetFilters(fleet, { ...DEFAULT_FILTERS, status: "unknown" }))).toEqual(["Machine #6"]);
    expect(names(applyFleetFilters(fleet, { ...DEFAULT_FILTERS, query: "3" }))).toEqual(["Machine #3"]);
  });

  it("does not mutate its input", () => {
    const before = names(fleet);
    applyFleetFilters(fleet, DEFAULT_FILTERS);
    expect(names(fleet)).toEqual(before);
  });

  it("treats never-scored as unknown, not healthy", () => {
    expect(statusOf(fleet[5])).toBe("unknown");
  });
});
