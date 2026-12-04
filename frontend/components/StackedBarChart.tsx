"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface BarSeries {
  key: string;
  label: string;
  color: string;
  /** Shown before the label in the legend, e.g. a status icon. */
  icon?: string;
}

// Stacked bars on one axis, with a table view of the same numbers (some
// status colours, e.g. warning yellow, are below 3:1 against the surface, so
// the chart alone must not be the only way to read them). Legend always shown (>= 2 series), so identity
// never rests on colour alone; a 2px surface-coloured stroke separates
// stacked segments; only the top segment gets rounded corners; recessive
// axes and grid; per-bar hover tooltip. Values and labels stay in text inks.
export function StackedBarChart({
  title,
  data,
  xKey,
  series,
  formatValue = (v) => String(v),
  formatX = (v) => v,
}: {
  title: string;
  data: Record<string, string | number>[];
  xKey: string;
  series: BarSeries[];
  formatValue?: (v: number) => string;
  formatX?: (v: string) => string;
}) {
  return (
    <figure className="rounded-lg border border-border bg-surface p-3">
      <figcaption className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-sm font-medium text-foreground">{title}</span>
        <span className="flex gap-3 text-xs text-ink-secondary">
          {series.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: s.color }} aria-hidden />
              {s.icon && <span aria-hidden>{s.icon}</span>}
              {s.label}
            </span>
          ))}
        </span>
      </figcaption>
      <div className="h-48">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--gridline)" />
            <XAxis
              dataKey={xKey}
              tickFormatter={formatX}
              tick={{ fontSize: 10, fill: "var(--ink-muted)" }}
              axisLine={{ stroke: "var(--gridline)" }}
              tickLine={false}
              minTickGap={24}
            />
            <YAxis
              tickFormatter={(v: number) => formatValue(v)}
              tick={{ fontSize: 10, fill: "var(--ink-muted)" }}
              axisLine={false}
              tickLine={false}
              width={48}
              allowDecimals={false}
            />
            <Tooltip
              cursor={{ fill: "var(--gridline)", opacity: 0.4 }}
              formatter={(value, name) => [
                formatValue(Number(value)),
                series.find((s) => s.key === name)?.label ?? String(name),
              ]}
              labelFormatter={(label) => formatX(String(label))}
              contentStyle={{
                background: "var(--surface)",
                border: "1px solid var(--border)",
                borderRadius: 8,
                fontSize: 12,
              }}
              labelStyle={{ color: "var(--ink-secondary)" }}
              itemStyle={{ color: "var(--foreground)" }}
            />
            {series.map((s, i) => (
              <Bar
                key={s.key}
                dataKey={s.key}
                stackId="stack"
                fill={s.color}
                stroke="var(--surface)"
                strokeWidth={2}
                maxBarSize={28}
                radius={i === series.length - 1 ? [4, 4, 0, 0] : 0}
                isAnimationActive={false}
              />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <details className="mt-2 text-xs">
        <summary className="cursor-pointer text-ink-muted">Show as table</summary>
        <table className="mt-2 w-full tabular-nums">
          <thead>
            <tr className="text-left text-ink-muted">
              <th className="py-1 font-medium" />
              {series.map((s) => (
                <th key={s.key} className="py-1 text-right font-medium">
                  {s.icon && <span aria-hidden>{s.icon} </span>}
                  {s.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data
              .filter((row) => series.some((s) => Number(row[s.key]) > 0))
              .map((row) => (
                <tr key={String(row[xKey])} className="border-t border-border">
                  <td className="py-1 text-ink-secondary">{formatX(String(row[xKey]))}</td>
                  {series.map((s) => (
                    <td key={s.key} className="py-1 text-right text-foreground">
                      {formatValue(Number(row[s.key]))}
                    </td>
                  ))}
                </tr>
              ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
