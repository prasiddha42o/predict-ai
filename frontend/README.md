# frontend

Next.js 16 dashboard for the PredictAI backend: live fleet status, alerts, a
maintenance planner, what-if analysis, analytics and model monitoring.

## Run it

```bash
cd frontend
npm install
npm run dev            # http://localhost:3000, expects the API on http://localhost:8000
```

Point it at another API with `NEXT_PUBLIC_API_URL` (and `NEXT_PUBLIC_WS_URL` for the live
feed). Both are inlined at build time.

## Pages

| Route | What it shows |
|---|---|
| `/` | Fleet: health counts, open alerts (pushed live), and the machine list with search, type/status filters and sorting (most at risk, name, recently scored). |
| `/machines/[id]` | One machine: status, failure probability or remaining life with its range, what drives the risk, a **what-if** panel, and live sensor trends. |
| `/alerts` | Alert history with state, severity, kind and machine filters, paged. |
| `/planner` | Machines ranked by the expected cost of leaving them running, with editable costs and horizon. |
| `/analytics` | Alert outcomes (time to acknowledge/clear, alerts that cleared unseen) and maintenance cost per month. |
| `/monitoring` | Feature and prediction drift against the training data. |
| `/maintenance` | Technician maintenance log. |

## Structure

```
app/          routes (App Router); every page is a client component fed by lib/api.ts
components/   NavBar, HealthBadge, StatTile, AlertsPanel, DriversPanel, WhatIfPanel,
              SensorChart, StackedBarChart, MaintenanceForm
lib/          api.ts (REST), useLiveFeed.ts (WebSocket with reconnect), fleet.ts
              (list filters and sorting), types.ts (mirrors the backend schemas)
__tests__/    Vitest + Testing Library
```

Live data: `useLiveFeed` keeps the latest tick per machine and hands alert events to a
callback; pages merge those into the REST snapshot and resync on reconnect.

Conventions: status is never shown by colour alone (icon + label), charts use the
validated palette tokens in `app/globals.css`, and every chart has a table view.

## Checks

```bash
npm run lint
npx tsc --noEmit
npm test               # Vitest
npm run build
```
