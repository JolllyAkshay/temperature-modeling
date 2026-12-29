import { useEffect, useMemo, useRef, useState } from "react";
import {
  CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Answer, Series, Status, ask, fetchSeries, fetchStatus } from "./api";

const GRIDS: [string, string][] = [
  ["pjm", "PJM"], ["ercot", "ERCOT"], ["miso", "MISO"], ["caiso", "CAISO"],
  ["nyiso", "NYISO"], ["isone", "ISO-NE"], ["spp", "SPP"],
];
const NAME = Object.fromEntries(GRIDS);

const TOOL_LABEL: Record<string, string> = {
  get_load: "Load",
  get_drivers: "Drivers",
  explain_change: "Change",
};

function shortDate(d: string) {
  const dt = new Date(d + "T12:00:00Z");
  return dt.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
}

function gw(v: number | null | undefined) {
  return v == null ? null : Math.round(v / 100) / 10;
}

function sourceText(s: Answer["sources"][number]) {
  const a = s.args;
  const grid = NAME[(a.grid || "").toLowerCase()] ?? a.grid ?? "";
  const when = a.day ? shortDate(a.day)
    : a.day_a && a.day_b ? `${shortDate(a.day_a)} → ${shortDate(a.day_b)}`
    : a.start && a.end ? `${shortDate(a.start)} – ${shortDate(a.end)}` : "";
  return `${TOOL_LABEL[s.tool] ?? s.tool} · ${grid} ${when}`.trim();
}

function fallbackNote(reason: string) {
  if (reason === "no_model") return "Answered from the data without the AI model (no model key set).";
  if (reason === "visitor_limit") return "Answered from the data without the AI model: you've used today's AI questions.";
  if (reason === "daily_limit") return "Answered from the data without the AI model: today's free AI allowance is used up.";
  if (reason === "busy") return "Answered from the data without the AI model: it was busy, try again in a minute.";
  if (reason === "ungrounded_numbers") return "The AI's answer quoted a number the data doesn't show, so this answer comes from the data alone.";
  return "Answered from the data without the AI model.";
}

export default function App() {
  const [grid, setGrid] = useState("pjm");
  const [series, setSeries] = useState<Series | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState<Status | null>(null);
  const [question, setQuestion] = useState("");
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [busy, setBusy] = useState(false);

  const picked = useRef(false);

  useEffect(() => {
    fetchStatus().then((st) => {
      setStatus(st);
      // Open on the first grid that has observed days, so the first answer has data behind it.
      const withData = Object.keys(NAME).find((g) => st.coverage?.[g]?.observed_last);
      if (withData) setGrid((g) => (picked.current || st.coverage?.[g]?.observed_last ? g : withData));
    }).catch(() => setStatus(null));
  }, []);
  useEffect(() => {
    setSeries(null); setError("");
    fetchSeries(grid).then(setSeries).catch((e) => setError(String(e.message || e)));
  }, [grid]);

  const rows = useMemo(() => (series?.days ?? []).map((r) => ({
    date: r.date,
    label: shortDate(r.date),
    actual: gw(r.actual_mw),
    ours: gw(r.ours_day_ahead_mw),
    operator: gw(r.operator_day_ahead_mw),
    forecast: r.date >= (series?.today ?? "") ? gw(r.latest_forecast_mw) : null,
  })), [series]);

  const suggestions = useMemo(() => {
    const last = series?.coverage.observed_last;
    const name = NAME[grid];
    if (!last) return series?.coverage.latest_run ? [`What is driving ${name} load tomorrow?`] : [];
    const prev = new Date(Date.parse(last + "T12:00:00Z") - 86400000).toISOString().slice(0, 10);
    return [
      `Why did ${name} load change from ${prev} to ${last}?`,
      `What drove ${name} load on ${last}?`,
    ];
  }, [series, grid]);

  async function submit(q: string) {
    const text = q.trim();
    if (!text || busy) return;
    setBusy(true); setError("");
    const history = answers.slice(-3).flatMap((a) => [
      { role: "user", content: a.question }, { role: "assistant", content: a.answer },
    ]);
    try {
      const a = await ask(text, history);
      setAnswers((prev) => [...prev, a]);
      setQuestion("");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page">
      <header>
        <h1>Why did grid load change?</h1>
        <p className="sub">
          Ask about daily electricity load on 7 US grids. Answers come from the forecaster's saved
          data, with the sources shown.
        </p>
        <div className="status">
          {status == null ? "Connecting…" : status.model_ready
            ? `AI model: ${status.model}`
            : "AI model not set up yet: answers come from the data alone"}
        </div>
      </header>

      <nav className="grids" aria-label="Grid">
        {GRIDS.map(([id, label]) => (
          <button key={id} className={id === grid ? "chip on" : "chip"} onClick={() => { picked.current = true; setGrid(id); }}>
            {label}
          </button>
        ))}
      </nav>

      <section className="card">
        <h2>{NAME[grid]} daily load, GW</h2>
        {error && !series && <p className="err">{error}</p>}
        {!series && !error && <p className="muted">Loading…</p>}
        {series && rows.length === 0 && (
          <p className="muted">No saved days for {NAME[grid]} yet.</p>
        )}
        {series && rows.length > 0 && (
          <div className="chart">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={rows} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}
                onClick={(e) => {
                  const d = (e?.activePayload?.[0]?.payload as { date?: string })?.date;
                  if (d) setQuestion(`What drove ${NAME[grid]} load on ${d}?`);
                }}>
                <CartesianGrid stroke="#e5e7eb" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} interval="preserveStartEnd" minTickGap={18} />
                <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} width={48} />
                <Tooltip formatter={(v) => (v == null ? "–" : `${v} GW`)} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                {series.today && <ReferenceLine x={shortDate(series.today)} stroke="#9ca3af" strokeDasharray="3 3" />}
                <Line name="Actual" dataKey="actual" stroke="#111827" strokeWidth={2} dot={false} connectNulls />
                <Line name="Our day-ahead" dataKey="ours" stroke="#2563eb" dot={false} connectNulls />
                <Line name="Operator day-ahead" dataKey="operator" stroke="#d97706" dot={false} connectNulls />
                <Line name="Latest forecast" dataKey="forecast" stroke="#2563eb" strokeDasharray="5 4" dot={false} connectNulls />
              </LineChart>
            </ResponsiveContainer>
            <p className="muted small">Tap a day to ask about it.</p>
          </div>
        )}
      </section>

      <section className="card">
        <h2>Ask</h2>
        <div className="answers">
          {answers.map((a) => (
            <article key={a.id} className="qa">
              <p className="q">{a.question}</p>
              <p className="a">{a.answer}</p>
              <div className="sources">
                {a.sources.map((s, i) => (
                  <span key={i} className={s.ok ? "src" : "src bad"}>{sourceText(s)}</span>
                ))}
              </div>
              <p className="meta">
                {a.mode === "model"
                  ? `AI answer · ${a.model} · ${a.usage.input_tokens + a.usage.output_tokens} tokens · ${(a.ms / 1000).toFixed(1)} s`
                  : fallbackNote(a.fallback_reason)}
              </p>
            </article>
          ))}
        </div>
        <div className="suggest">
          {suggestions.map((s) => (
            <button key={s} className="chip ghost" onClick={() => submit(s)} disabled={busy}>{s}</button>
          ))}
        </div>
        <form onSubmit={(e) => { e.preventDefault(); submit(question); }} className="ask">
          <input value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={500}
            placeholder={`e.g. Why was ${NAME[grid]} load higher yesterday?`} aria-label="Question" />
          <button type="submit" disabled={busy || !question.trim()}>{busy ? "Thinking…" : "Ask"}</button>
        </form>
        {error && series && <p className="err">{error}</p>}
      </section>

      <footer className="muted small">
        Numbers in an answer must appear in the data the agent looked up, or the answer is replaced
        by one written from the data alone. Load questions only; no prices or trading advice.
      </footer>
    </div>
  );
}
