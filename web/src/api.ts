export const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") ?? "";

export type SeriesRow = {
  date: string;
  actual_mw: number | null;
  ours_day_ahead_mw: number | null;
  operator_day_ahead_mw: number | null;
  latest_forecast_mw: number | null;
};

export type Coverage = {
  observed_first: string | null;
  observed_last: string | null;
  latest_run: string | null;
};

export type Series = { grid: string; today: string; days: SeriesRow[]; coverage: Coverage };

export type Source = { tool: string; args: Record<string, string>; ok: boolean };

export type Answer = {
  id: string;
  question: string;
  answer: string;
  mode: "model" | "fallback";
  fallback_reason: string;
  model: string | null;
  sources: Source[];
  checks: { grounded: boolean; ungrounded: string[] };
  usage: { input_tokens: number; output_tokens: number };
  ms: number;
};

export type Status = {
  model: string;
  model_ready: boolean;
  tracing: string;
  coverage?: Record<string, Coverage>;
};

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${API_BASE}${path}`);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `HTTP ${r.status}`);
  return r.json();
}

export const fetchSeries = (grid: string) => get<Series>(`/v1/series/${grid}?days=45`);
export const fetchStatus = () => get<Status>(`/v1/agent/status`);

export async function ask(question: string, history: { role: string; content: string }[]): Promise<Answer> {
  const r = await fetch(`${API_BASE}/v1/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail ?? `HTTP ${r.status}`);
  return body as Answer;
}
