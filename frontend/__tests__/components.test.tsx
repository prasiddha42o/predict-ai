import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { HealthBadge } from "@/components/HealthBadge";
import { AlertsPanel } from "@/components/AlertsPanel";
import { DriversPanel } from "@/components/DriversPanel";
import type { Alert } from "@/lib/types";

afterEach(cleanup);

describe("HealthBadge", () => {
  it("never shows an unscored machine as healthy", () => {
    render(<HealthBadge status={null} />);
    expect(screen.getByText("Unscored")).toBeTruthy();
    expect(screen.queryByText("Normal")).toBeNull();
  });

  it("pairs every status with a text label, not colour alone", () => {
    for (const [status, label] of [
      ["normal", "Normal"],
      ["warning", "Warning"],
      ["critical", "Critical"],
      ["unknown", "Insufficient data"],
    ] as const) {
      const { unmount } = render(<HealthBadge status={status} />);
      expect(screen.getByText(label)).toBeTruthy();
      unmount();
    }
  });
});

const alert = (p: Partial<Alert>): Alert => ({
  id: 1,
  machine_id: 7,
  machine_name: "Machine #7",
  ts: "2026-12-01T10:00:00+00:00",
  severity: "critical",
  kind: "failure_probability",
  message: "Failure probability has reached 90%.",
  recommended_action: "Inspect tool wear.",
  acknowledged: false,
  acknowledged_at: null,
  resolved_at: null,
  state: "active",
  ...p,
});

describe("AlertsPanel", () => {
  it("shows an empty state", () => {
    render(<AlertsPanel alerts={[]} emptyText="Nothing open." />);
    expect(screen.getByText("Nothing open.")).toBeTruthy();
  });

  it("names and links the machine, and acknowledges active alerts only", () => {
    const onAck = vi.fn();
    render(
      <AlertsPanel
        alerts={[alert({ id: 1 }), alert({ id: 2, state: "acknowledged", acknowledged: true, acknowledged_at: "2026-12-01T10:05:00+00:00" })]}
        onAcknowledge={onAck}
      />
    );
    const links = screen.getAllByRole("link", { name: "Machine #7" });
    expect(links[0].getAttribute("href")).toBe("/machines/7");
    const buttons = screen.getAllByRole("button", { name: "Acknowledge" });
    expect(buttons).toHaveLength(1);
    fireEvent.click(buttons[0]);
    expect(onAck).toHaveBeenCalledWith(1);
    expect(screen.getByText("Needs attention")).toBeTruthy();
    expect(screen.getByText("Acknowledged")).toBeTruthy();
  });

  it("says when a resolved alert's condition cleared", () => {
    render(<AlertsPanel alerts={[alert({ state: "resolved", resolved_at: "2026-12-01T11:00:00+00:00" })]} />);
    expect(screen.getByText("Resolved")).toBeTruthy();
    expect(screen.getByText(/Condition cleared/)).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("DriversPanel", () => {
  it("says 'no strong signal' instead of ranking noise", () => {
    render(
      <DriversPanel
        explanation={{
          signal_strength: "weak",
          driver_groups: [{ group: "thermal", features: ["temp_diff_k"], shap_value: 0.1, pct: 60 }],
        } as never}
      />
    );
    expect(screen.getByText(/no strong signal/i)).toBeTruthy();
  });
});
