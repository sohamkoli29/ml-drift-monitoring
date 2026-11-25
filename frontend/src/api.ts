// Typed access to the gateway. Every visual in the app is drawn from these endpoints.

export type Level = "none" | "medium" | "high";
export type Detector = "psi" | "ks" | "wasserstein";
export const DETECTORS: Detector[] = ["psi", "ks", "wasserstein"];
export const DETECTOR_NAMES: Record<Detector, string> = {
  psi: "PSI",
  ks: "KS",
  wasserstein: "Wasserstein",
};

export interface Heartbeat {
  status?: string;
  age_s: number | null;
  alive: boolean;
  stage?: string;
  auto?: boolean;
}

export interface Job {
  id: string;
  kind: string;
  title: string;
  total_windows: number;
  sent_windows: number;
  sent_rows: number;
  status: "running" | "done" | "stopped" | "failed";
  message: string;
}

export interface Status {
  serving: { ok: boolean; model_version?: string; algorithm?: string; error?: string };
  stage: "watching" | "collecting" | "training" | "verifying";
  policy: {
    streak: number;
    cooldown_until: number;
    onset_window: number | null;
    last_window: number;
    last_reason: string;
    promoted_version: string | null;
    old_version: string | null;
    attempts: number;
    required: {
      medium_streak: number;
      min_agreeing: number;
      min_labeled_rows: number;
      cooldown_after_attempt: number;
      cooldown_after_rollback: number;
    };
  };
  progress: { have: number; need: number; verifying?: boolean } | null;
  heartbeats: Record<"monitor" | "retrain", Heartbeat>;
  paused: boolean;
  auto_retrain: boolean;
  recipe: string;
  rows: number;
  labeled: number;
  window_size: number;
  latest_window: {
    id: number;
    severity: Level;
    n_agreeing: number;
    n_applicable: number;
    f1: number | null;
  } | null;
  job: Job | null;
  demo: { active: boolean; step?: number; total?: number } | null;
  last_event_id: number;
  features: { numeric: string[]; categorical: string[] };
  limitations: string[];
}

export interface TopFeature {
  feature: string;
  psi: number;
  text: string;
  kind: "numeric" | "categorical";
}

export interface WindowSummary {
  id: number;
  start_id: number;
  end_id: number;
  severity: Level;
  n_agreeing: number;
  n_applicable: number;
  model_versions: string[];
  f1: number | null;
  labeled: number;
  truth: { drift_active: boolean; intensity: number; shifted_features: string[] } | null;
  levels: Record<Detector, Level>;
  agreeing: Detector[];
  applicable: Detector[];
  top_features: TopFeature[];
  prediction_psi: { value: number; flagged: boolean } | null;
}

export interface FeatureScore {
  score: number;
  flagged: boolean;
  p_value: number | null;
  threshold: number | null;
}

export interface PsiPayload {
  labels: string[];
  edges: number[] | null;
  reference: number[];
  current: number[];
  terms: number[];
  value: number;
  flag: number;
  levels: { medium: number; high: number };
}

export interface KsPayload {
  x: number[];
  reference_cdf: number[];
  current_cdf: number[];
  d: number;
  x_at_d: number;
  reference_at_d: number;
  current_at_d: number;
  p_value: number;
  alpha: number;
  flagged: boolean;
}

export interface WassersteinPayload {
  edges: number[];
  reference_hist: number[];
  current_hist: number[];
  grid: number[];
  cdf_difference: number[];
  moves: { q: number; from: number; to: number }[];
  distance: number;
  reference_std: number;
  value: number;
  threshold: number;
  flagged: boolean;
}

export interface FeatureDetail {
  window_id: number;
  feature: string;
  kind: "numeric" | "categorical";
  severity: Level;
  scores: Record<Detector, FeatureScore | null>;
  psi: PsiPayload;
  ks: KsPayload | null;
  wasserstein: WassersteinPayload | null;
  not_applicable_reason?: string;
}

export interface LoopEvent {
  id: number;
  ts: number;
  type: string;
  window_id: number | null;
  caption: string;
  payload: Record<string, unknown>;
}

export interface Attempt {
  ts: number;
  window: number;
  champion: string;
  challenger: string;
  manual: boolean;
  recipe: string;
  champion_f1: number;
  challenger_f1: number;
  gain: number;
  champion_ms_per_row: number;
  challenger_ms_per_row: number;
  latency_ratio: number;
  rows: number;
  promote: boolean;
  reason: string;
  live_check?: { new_f1: number; old_f1: number; rows: number; new_version: string; old_version: string };
}

export interface ModelVersion {
  version: string;
  aliases: string[];
  tags: Record<string, string>;
  created_ms: number | null;
  metrics: Record<string, number>;
}

export interface Models {
  versions: ModelVersion[];
  history: LoopEvent[];
  attempts: Attempt[];
}

export interface Performance {
  windows: {
    id: number;
    f1: number | null;
    labeled: number;
    severity: Level;
    model_versions: string[];
    truth: WindowSummary["truth"];
  }[];
  markers: { type: string; window_id: number | null; caption: string; payload: Record<string, unknown> }[];
  true_onset_window: number | null;
}

export interface Traffic {
  rows: number;
  rows_per_s: number;
  p50_ms: number | null;
  p95_ms: number | null;
  p99_ms: number | null;
  by_source: Record<string, number>;
  by_model_version: Record<string, number>;
  timeline: { t: number; rows: number; avg_latency_ms: number }[];
  job: Job | null;
}

export interface HeatGrid {
  features: string[];
  detectors: Detector[];
  windows: {
    window_id: number;
    severity: Level;
    cells: Record<string, Partial<Record<Detector, { score: number; flagged: boolean; threshold: number | null }>>>;
  }[];
}

export interface Scenario {
  name: string;
  kind: string;
  description: string;
  windows: number;
  onset: number;
  strength: number;
}

export class ApiError extends Error {
  detail: Record<string, unknown>;
  constructor(message: string, detail: Record<string, unknown>) {
    super(message);
    this.detail = detail;
  }
}

async function handle<T>(r: Response): Promise<T> {
  const text = await r.text();
  const body = text ? JSON.parse(text) : {};
  if (!r.ok) {
    const msg =
      (body && (body.error as string)) ||
      `The server answered ${r.status}. Check that the gateway is running.`;
    throw new ApiError(msg, body);
  }
  return body as T;
}

export async function get<T>(path: string): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path);
  } catch {
    throw new ApiError("The gateway is not reachable. Is `docker compose up` running?", {});
  }
  return handle<T>(r);
}

export async function post<T>(path: string, body?: unknown): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path, {
      method: "POST",
      headers: body instanceof FormData ? undefined : { "content-type": "application/json" },
      body: body instanceof FormData ? body : JSON.stringify(body ?? {}),
    });
  } catch {
    throw new ApiError("The gateway is not reachable. Is `docker compose up` running?", {});
  }
  return handle<T>(r);
}

export const fmt = {
  f1: (v: number | null | undefined) => (v == null ? "–" : v.toFixed(3)),
  num: (v: number | null | undefined, d = 3) => (v == null ? "–" : v.toFixed(d)),
  int: (v: number | null | undefined) => (v == null ? "–" : Math.round(v).toLocaleString("en-IN")),
  pct: (v: number | null | undefined, d = 1) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`),
  p: (v: number) => (v < 1e-4 ? v.toExponential(1) : v.toFixed(4)),
  feature: (f: string) => f.replace(/_/g, " "),
};
