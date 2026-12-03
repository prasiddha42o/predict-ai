"use client";

import Link from "next/link";
import type { Alert, AlertSeverity, AlertState } from "@/lib/types";

const SEVERITY_CONFIG: Record<AlertSeverity, { icon: string; dot: string }> = {
  warning: { icon: "▲", dot: "bg-status-warning" },
  critical: { icon: "■", dot: "bg-status-critical" },
};

const STATE_LABEL: Record<AlertState, string> = {
  active: "Needs attention",
  acknowledged: "Acknowledged",
  resolved: "Resolved",
};

function when(ts: string) {
  return new Date(ts).toLocaleString();
}

export function AlertsPanel({
  alerts,
  onAcknowledge,
  emptyText = "No open alerts.",
}: {
  alerts: Alert[];
  onAcknowledge?: (id: number) => void;
  emptyText?: string;
}) {
  if (alerts.length === 0) {
    return (
      <div className="rounded-lg border border-border bg-surface p-4 text-sm text-ink-muted">
        {emptyText}
      </div>
    );
  }

  return (
    <ul className="flex flex-col gap-2">
      {alerts.map((alert) => {
        const cfg = SEVERITY_CONFIG[alert.severity];
        return (
          <li
            key={alert.id}
            className={`flex items-start gap-3 rounded-lg border border-border bg-surface p-3 ${
              alert.state === "resolved" ? "opacity-70" : ""
            }`}
          >
            <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${cfg.dot}`} aria-hidden />
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-medium uppercase tracking-wide text-ink-muted">
                  {cfg.icon} {alert.severity}
                </span>
                <Link
                  href={`/machines/${alert.machine_id}`}
                  className="text-sm font-medium text-foreground hover:underline"
                >
                  {alert.machine_name}
                </Link>
                <span className="text-xs text-ink-muted">{when(alert.ts)}</span>
                <span className="rounded-full border border-border px-2 py-0.5 text-xs text-ink-secondary">
                  {STATE_LABEL[alert.state]}
                </span>
              </div>
              <p className="mt-0.5 text-sm text-foreground">{alert.message}</p>
              <p className="mt-0.5 text-sm text-ink-secondary">
                Recommended action: {alert.recommended_action}
              </p>
              {(alert.acknowledged_at || alert.resolved_at) && (
                <p className="mt-0.5 text-xs text-ink-muted">
                  {alert.acknowledged_at && `Acknowledged ${when(alert.acknowledged_at)}`}
                  {alert.acknowledged_at && alert.resolved_at && " · "}
                  {alert.resolved_at && `Condition cleared ${when(alert.resolved_at)}`}
                </p>
              )}
            </div>
            {onAcknowledge && alert.state === "active" && (
              <button
                onClick={() => onAcknowledge(alert.id)}
                className="shrink-0 rounded-md border border-border px-2.5 py-1 text-xs font-medium text-foreground hover:bg-background"
              >
                Acknowledge
              </button>
            )}
          </li>
        );
      })}
    </ul>
  );
}
