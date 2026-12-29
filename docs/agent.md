# Grid agent (milestone 1)

Answers "why did load change?" for the 7 grids by calling three functions
over the forecaster's saved data, then writing two or three sentences. The
plan behind it: "LLM agent for the grid load forecaster: plan" (Claude Doc).

## How a question is answered

1. `agent_api.py` takes `POST /v1/ask {"question"}`.
2. `agent/loop.py` checks the question, then lets the model (Groq,
   `openai/gpt-oss-120b`) call tools for at most 2 rounds.
3. `agent/tools.py` does all the arithmetic: `get_load`, `get_drivers`,
   `explain_change`. Results are small, in GW, so a question stays near
   6,000 tokens.
4. `agent/guard.py` checks every number in the answer against the tool
   results. If one isn't there, or the model can't be called, the answer
   is written from the tools alone (`agent/fallback.py`) and says so.
5. `agent/tracing.py` writes one JSON line per question and, when Langfuse
   keys are set, sends the same trace to Langfuse.

## Where the data comes from

| What | Written by | Saved to |
|---|---|---|
| Drivers of each forecast day, per refresh | `precache_forecasts.py` -> `api_cache/agent/<iso>_run.json` | `agent-data` branch, `runs/<iso>.jsonl` (refresh workflow) |
| Past days: actual load, model on observed weather, drivers | `agent_history.py observed` | `agent-data` branch, `observed/<iso>.jsonl` (daily workflow) |
| Day-ahead scores, ours and the operator's | `daily_scoreboard.py` | copied to `agent_data/scoreboard.csv` |

Drivers are XGBoost's exact per-feature contributions (Tree SHAP), grouped
the way the dashboard's explainability panel groups them. They add up to the
model's prediction. The level correction is shown separately.

PJM has no actual load until the `PJM_API_KEY` secret is set, so it has no
observed days yet.

## Limits (Groq free tier)

Groq's free tier allows about 8,000 tokens and 10 requests a minute, 200,000
tokens and 100 requests a day on `gpt-oss-120b`, for the whole account.
`agent/limits.py` caps the model at 3 questions per visitor and 20 a day, and
waits for room in the per-minute window. Past a cap, answers come from the
data without the model.

## Tests

- **Every pull request** (`agent_tests.yml`, free): tool tests with known
  answers on `tests/fixtures/agent_data`, the loop with a scripted model, the
  API, feature recording on a small real XGBoost model, and the web build.
- **On demand** (`agent_eval.yml`): 8 questions to the real model, graded by
  code. Needs `GROQ_API_KEY`.

## Running it locally

    pip install -r requirements.txt
    python agent_history.py observed --days 30 --out agent_data   # needs model files + operator archive
    GROQ_API_KEY=... uvicorn agent_api:app --port 8002
    cd web && npm ci && VITE_API_BASE=http://localhost:8002 npm run dev

## Settings

| Variable | Default | What it does |
|---|---|---|
| `GROQ_API_KEY` | unset | Without it, answers come from the data alone |
| `AGENT_MODEL` | `openai/gpt-oss-120b` | Groq model id |
| `AGENT_DATA_DIR` | `./agent_data` | Saved history |
| `AGENT_LOG_PATH` | `api_cache/agent_log.jsonl` | One JSON line per question |
| `AGENT_PER_VISITOR_DAY` / `AGENT_PER_DAY` | 3 / 20 | Model questions allowed |
| `AGENT_REQUIRE_KEY` | unset | `1` requires `X-API-Key` from `GRID_API_KEYS` |
| `LANGFUSE_SECRET_KEY`, `LANGFUSE_PROJECT_ID`, `LANGFUSE_HOST` | unset | Optional Langfuse traces |
