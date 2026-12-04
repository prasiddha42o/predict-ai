// Mirrors backend/app/schemas.py. Kept hand-written rather than generated --
// small enough surface that a generator would be more ceremony than value.

export type MachineType = "milling" | "turbofan";
// "unknown": scored, but the model had too little data to judge (e.g. a
// turbofan engine still filling its 30-cycle window). Not the same as healthy.
export type HealthStatus = "unknown" | "normal" | "warning" | "critical";
export type AlertSeverity = "warning" | "critical";
export type AlertKind = "failure_probability" | "anomaly_score" | "rul";
// active: open, nobody on it · acknowledged: open, someone on it ·
// resolved: the condition cleared (backend/app/alerts.py).
export type AlertState = "active" | "acknowledged" | "resolved";

export interface Machine {
  id: number;
  name: string;
  machine_type: MachineType;
  quality_type: string | null;
  created_at: string;
}

export interface MachineSummary extends Machine {
  latest_status: HealthStatus | null;
  latest_failure_probability: number | null;
  latest_anomaly_score: number | null;
  latest_rul_cycles: number | null;
  latest_prediction_ts: string | null;
}

export interface FailureDriver {
  feature: string;
  shap_value: number;
  pct: number;
}

// SHAP attribution aggregated into physical groups (power, wear, thermal,
// quality) -- see backend/app/ml/inference_milling.py.
export interface DriverGroup {
  group: string;
  features: string[];
  shap_value: number;
  pct: number;
}

export interface PredictionExplanation {
  failure_drivers?: FailureDriver[];
  driver_groups?: DriverGroup[];
  signal_strength?: "strong" | "weak";
  max_group_log_odds?: number;
  anomaly_signals?: string[];
  isoforest_score?: number;
  isoforest_threshold?: number;
  autoencoder_score?: number;
  autoencoder_threshold?: number;
  window_cycles?: number;
  rul_cap?: number;
  // Stage-aware RUL (ml/rul_hybrid.py): which model produced the estimate,
  // both models' raw estimates, and the fitted confidence range.
  rul_model?: "lstm" | "ridge";
  lstm_rul?: number;
  ridge_rul?: number | null;
  rul_low?: number;
  rul_high?: number;
  interval_coverage?: number;
  critical_margin_cycles?: number;
  note?: string | null;
}

export interface Prediction {
  id: number;
  machine_id: number;
  ts: string;
  failure_probability: number | null;
  anomaly_score: number | null;
  rul_cycles: number | null;
  status: HealthStatus;
  explanation: PredictionExplanation | null;
}

export interface Reading {
  id: number;
  machine_id: number;
  ts: string;
  cycle: number | null;
  payload: Record<string, number | string>;
}

export interface Alert {
  id: number;
  machine_id: number;
  machine_name: string;
  ts: string;
  severity: AlertSeverity;
  kind: AlertKind;
  message: string;
  recommended_action: string;
  acknowledged: boolean;
  acknowledged_at: string | null;
  resolved_at: string | null;
  state: AlertState;
}

// GET /alerts filters; "open" = active or acknowledged.
export interface AlertQuery {
  state?: AlertState | "open";
  severity?: AlertSeverity;
  kind?: AlertKind;
  machine_id?: number;
  limit?: number;
  offset?: number;
}

export interface Page<T> {
  items: T[];
  total: number;
}

export interface MaintenanceRecord {
  id: number;
  machine_id: number;
  maintenance_date: string;
  issue: string;
  action_taken: string;
  parts_replaced: string | null;
  technician: string;
  cost: number;
  created_at: string;
}

export interface MaintenanceRecordInput {
  machine_id: number;
  maintenance_date: string;
  issue: string;
  action_taken: string;
  parts_replaced?: string | null;
  technician: string;
  cost: number;
}

// Messages on /ws/live -- see backend/app/ws.py. Tagged by `type`.
export interface LiveTick {
  type: "tick";
  machine_id: number;
  machine_name: string;
  machine_type: MachineType;
  reading: Record<string, number | string>;
  cycle: number | null;
  prediction: {
    id: number;
    failure_probability: number | null;
    anomaly_score: number | null;
    rul_cycles: number | null;
    status: HealthStatus;
    ts: string;
    explanation: PredictionExplanation | null;
  };
}

export type AlertEventKind = "raised" | "escalated" | "resolved" | "acknowledged";

export interface LiveAlertEvent {
  type: "alert";
  event: AlertEventKind;
  alert: Alert;
}

export type LiveMessage = LiveTick | LiveAlertEvent;

// GET /monitoring/drift -- see backend/app/routers/monitoring.py.
export type DriftStatus = "stable" | "moderate" | "shifted" | "out_of_range" | "insufficient_data";

export interface FeatureDrift {
  feature: string;
  n: number;
  status: DriftStatus;
  psi?: number;
  ks?: number;
  out_of_range?: number;
  mean?: number;
  ref_mean?: number;
}

export interface PredictionSignal {
  value: number | null;
  reference: number;
  status: DriftStatus;
  expected_range?: [number, number];
  alert_above?: number;
}

export interface DriftSection {
  reference: string;
  n_readings: number;
  status: DriftStatus;
  features: FeatureDrift[];
  predictions?: {
    mean_failure_probability: PredictionSignal;
    anomaly_rate: PredictionSignal;
  };
}

export interface DriftReport {
  generated_at: string;
  window_hours: number;
  status: DriftStatus;
  thresholds: { psi_moderate: number; psi_shifted: number; out_of_range_alert: number; min_samples: number };
  milling: DriftSection;
  turbofan: DriftSection;
}

// GET /planner -- see backend/app/planner.py.
export type PlanRecommendation = "service_now" | "monitor" | "no_action" | "no_estimate";

export interface PlanRow {
  machine_id: number;
  machine_name: string;
  machine_type: MachineType;
  status: HealthStatus | null;
  risk_basis: string;
  failure_probability: number | null;
  rul_cycles: number | null;
  expected_failure_cost: number | null;
  net_saving_if_serviced: number | null;
  recommendation: PlanRecommendation;
  open_alerts: number;
  last_maintenance_date: string | null;
  latest_prediction_ts: string | null;
}

export interface Plan {
  cost_unplanned_failure: number;
  cost_planned_maintenance: number;
  horizon_cycles: number;
  break_even_probability: number;
  calibrated: boolean;
  expected_failure_cost_total: number;
  machines_to_service: number;
  expected_saving_if_serviced: number;
  rows: PlanRow[];
}

export interface PlanQuery {
  failure_cost?: number;
  maintenance_cost?: number;
  horizon_cycles?: number;
}

// GET /analytics -- see backend/app/routers/analytics.py.
export interface KindOutcome {
  kind: AlertKind;
  raised: number;
  active: number;
  acknowledged: number;
  resolved: number;
  resolved_unacknowledged: number;
  median_minutes_to_acknowledge: number | null;
  median_minutes_to_resolve: number | null;
}

export interface MachineValue {
  machine_id: number;
  machine_name: string;
  value: number;
}

export interface Analytics {
  days: number;
  since: string;
  alerts: {
    total: number;
    open: number;
    by_kind: KindOutcome[];
    daily: { day: string; warning: number; critical: number }[];
    top_machines: MachineValue[];
  };
  maintenance: {
    records: number;
    total_cost: number;
    median_cost: number | null;
    monthly: { month: string; milling: number; turbofan: number; records: number }[];
    top_machines_by_cost: MachineValue[];
    followed_alert_share: number | null;
    alert_lead_days: number;
  };
}

// POST /machines/{id}/what-if -- see backend/app/routers/whatif.py.
export interface MillingReadingInput {
  air_temp_k: number;
  process_temp_k: number;
  rotational_speed_rpm: number;
  torque_nm: number;
  tool_wear_min: number;
}

export interface WhatIfInput {
  reading?: MillingReadingInput;
  offsets_sd?: Record<string, number>;
}

export interface ScenarioScore {
  status: HealthStatus;
  failure_probability: number | null;
  failure_risk: number | null;
  risk_basis: string;
  anomaly_score: number | null;
  rul_cycles: number | null;
  expected_failure_cost: number | null;
  recommendation: PlanRecommendation;
  explanation: PredictionExplanation | null;
  inputs: Record<string, number | string>;
}

export interface WhatIfResult {
  machine_id: number;
  machine_type: MachineType;
  baseline: ScenarioScore | null;
  scenario: ScenarioScore;
  adjustable: { name: string; sd: number; value: number }[];
  max_offset_sd: number;
}
