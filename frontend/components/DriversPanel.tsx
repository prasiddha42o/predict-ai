import type { DriverGroup, PredictionExplanation } from "@/lib/types";

// "Why" panel for a milling prediction. Follows the presentation rules saved
// with the model (models/failure_classifier/explainability.json):
//  - collinear features are shown as one physical group, not split three ways;
//  - values are shares of the model's attribution (log-odds), not
//    probabilities, and the panel says so;
//  - when nothing pushes the prediction much, it says "no strong signal"
//    instead of ranking noise.
export function DriversPanel({ explanation }: { explanation: PredictionExplanation }) {
  const groups = explanation.driver_groups;

  if (!groups) {
    // Predictions stored before grouped explanations existed.
    const drivers = explanation.failure_drivers ?? [];
    if (drivers.length === 0) return null;
    return (
      <Panel>
        <ul className="flex flex-col gap-1">
          {drivers.map((d) => (
            <li key={d.feature} className="flex items-center justify-between text-sm">
              <span>{d.feature}</span>
              <span className="tabular-nums text-ink-secondary">
                {d.pct >= 0 ? "+" : ""}
                {d.pct.toFixed(1)}%
              </span>
            </li>
          ))}
        </ul>
      </Panel>
    );
  }

  if (explanation.signal_strength === "weak") {
    return (
      <Panel>
        <p className="text-sm text-ink-secondary">
          <span className="font-medium text-foreground">No strong signal.</span> No group of
          sensors is pushing this reading toward failure.
        </p>
      </Panel>
    );
  }

  return (
    <Panel>
      <ul className="flex flex-col gap-2.5">
        {groups.map((g) => (
          <GroupRow key={g.group} group={g} />
        ))}
      </ul>
      <p className="mt-3 text-xs text-ink-muted">
        Share of the model&apos;s total attribution (SHAP, log-odds), not a probability.
      </p>
    </Panel>
  );
}

function Panel({ children }: { children: React.ReactNode }) {
  return (
    <section className="rounded-lg border border-border bg-surface p-4">
      <h2 className="mb-2 text-sm font-medium text-ink-secondary">What is driving the risk</h2>
      {children}
    </section>
  );
}

function GroupRow({ group }: { group: DriverGroup }) {
  const raises = group.shap_value > 0;
  return (
    <li className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <span className="text-foreground">{group.group}</span>
        <span className="shrink-0 tabular-nums text-ink-secondary">
          {Math.abs(group.pct).toFixed(0)}% · {raises ? "raises risk" : "lowers risk"}
        </span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-gridline" aria-hidden>
        <div
          className={`h-1.5 rounded-full ${raises ? "bg-status-critical" : "bg-ink-muted"}`}
          style={{ width: `${Math.min(Math.abs(group.pct), 100)}%` }}
        />
      </div>
      <span className="text-xs text-ink-muted">{group.features.join(", ")}</span>
    </li>
  );
}
