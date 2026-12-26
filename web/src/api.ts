export type RegionId = "BC" | "AB" | "ON_EX_NW";

// Fixed order, and Ontario is always listed: it kept changing its clocks, so it is the control.
export const REGIONS: { id: RegionId; name: string; tz: string }[] = [
  { id: "BC", name: "BC", tz: "America/Vancouver" },
  { id: "AB", name: "Alberta", tz: "America/Edmonton" },
  { id: "ON_EX_NW", name: "Ontario (control)", tz: "America/Toronto" },
];

export interface Forecast {
  window_date: string;
  data_label: string;
  model: string;
  run_id: string;
  created_at: string;
  commit: string;
  committed_at: string;
  regions: {
    region: RegionId;
    window_start_utc: string;
    by_hour: { local_hour: number; target_start_utc: string; y_pred_mw: number }[];
  }[];
}

export interface DayScore {
  window_date: string;
  region: RegionId;
  data_label: string;
  headline_model: string;
  models: Record<string, { mape: number; mae_mw: number; hours: number; run_id: string }>;
  forecast_commit: string;
}

export interface Miss extends DayScore {
  by_hour: { local_hour: number; y_pred_mw: number; y_mw: number }[];
}

export interface Scores {
  latest: Miss[];
  summary: { region: RegionId; model: string; days: number; mape: number; mae_mw: number; headline: boolean }[];
  days: DayScore[];
  rejected: { file: string; problem: string }[];
}

export interface Comparison {
  period: string;
  change: string;
  first_day: string;
  last_day: string;
  model: string;
  feature_set: string;
  run_id: string;
  data_label: string;
  regions: {
    region: RegionId;
    mape_before: number;
    mape_after: number;
    jump: number;
    jump_lo: number;
    jump_hi: number;
    jump_minus_ontario?: number;
    jump_minus_ontario_lo?: number;
    jump_minus_ontario_hi?: number;
    by_hour: { local_hour: number; before: number; after: number }[];
  }[];
}

/** null means the service answered that there is nothing yet. */
export async function get<T>(path: string): Promise<T | null> {
  const response = await fetch(path);
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`${path} answered ${response.status}`);
  return (await response.json()) as T;
}
