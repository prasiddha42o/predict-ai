export function StatTile({
  label,
  value,
  detail,
  tone = "default",
}: {
  label: string;
  value: string | number;
  /** Secondary line under the value, e.g. an uncertainty range. */
  detail?: string;
  tone?: "default" | "good" | "warning" | "critical";
}) {
  const toneClass = {
    default: "text-foreground",
    good: "text-status-good",
    warning: "text-status-warning",
    critical: "text-status-critical",
  }[tone];

  return (
    <div className="rounded-lg border border-border bg-surface px-4 py-3">
      <div className="text-xs text-ink-muted">{label}</div>
      <div className={`mt-1 text-2xl font-semibold ${toneClass}`}>{value}</div>
      {detail && <div className="mt-0.5 text-xs text-ink-muted">{detail}</div>}
    </div>
  );
}
