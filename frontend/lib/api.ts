// Thin REST client. Every function is a one-line fetch wrapper -- no
// generated SDK, no query-caching library, since the dashboard's real-time
// truth comes from the WebSocket (see useLiveFeed) and REST is only used for
// the initial load, history views and user-initiated writes (acknowledge,
// maintenance).

import type {
  Alert,
  AlertQuery,
  Analytics,
  DriftReport,
  MachineSummary,
  MaintenanceRecord,
  MaintenanceRecordInput,
  Page,
  Plan,
  PlanQuery,
  Prediction,
  Reading,
  WhatIfInput,
  WhatIfResult,
} from "./types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await send(path, init);
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

// For list endpoints that report their full match count in X-Total-Count.
async function requestPage<T>(path: string): Promise<Page<T>> {
  const res = await send(path);
  const items = (await res.json()) as T[];
  const total = Number(res.headers.get("X-Total-Count") ?? items.length);
  return { items, total };
}

function queryString(params: object): string {
  const entries = Object.entries(params).filter(([, v]) => v !== undefined && v !== "");
  return entries.length ? "?" + new URLSearchParams(entries.map(([k, v]) => [k, String(v)])) : "";
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(`${BASE_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
    cache: "no-store",
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`${init?.method ?? "GET"} ${path} -> ${res.status}: ${body}`);
  }
  return res;
}

export const api = {
  listMachines: () => request<MachineSummary[]>("/machines"),
  getMachine: (id: number) => request<MachineSummary>(`/machines/${id}`),
  getMachineReadings: (id: number, limit = 100) =>
    request<Reading[]>(`/machines/${id}/readings?limit=${limit}`),
  getMachinePredictions: (id: number, limit = 100) =>
    request<Prediction[]>(`/machines/${id}/predictions?limit=${limit}`),

  whatIf: (id: number, body: WhatIfInput, signal?: AbortSignal) =>
    request<WhatIfResult>(`/machines/${id}/what-if`, {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),

  getDrift: (hours = 1) => request<DriftReport>(`/monitoring/drift?hours=${hours}`),
  getPlan: (query: PlanQuery = {}) => request<Plan>(`/planner${queryString(query)}`),
  getAnalytics: (days = 90) => request<Analytics>(`/analytics?days=${days}`),

  listAlerts: (query: AlertQuery = {}) => requestPage<Alert>(`/alerts${queryString(query)}`),
  acknowledgeAlert: (id: number) =>
    request<Alert>(`/alerts/${id}/acknowledge`, { method: "POST" }),

  listMaintenance: (machineId?: number) =>
    request<MaintenanceRecord[]>(
      `/maintenance${machineId != null ? `?machine_id=${machineId}` : ""}`
    ),
  createMaintenance: (payload: MaintenanceRecordInput) =>
    request<MaintenanceRecord>("/maintenance", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteMaintenance: (id: number) =>
    request<void>(`/maintenance/${id}`, { method: "DELETE" }),
};

export const WS_URL =
  process.env.NEXT_PUBLIC_WS_URL ?? BASE_URL.replace(/^http/, "ws") + "/ws/live";
