"""
The grid agent: answers "why did load change?" questions by calling a few
functions over the forecaster's saved data, then writing a short answer.

  drivers.py  what pushed each forecast or day up or down, in MW
  store.py    reads the saved history (runs, observed days, scoreboard)
  tools.py    the functions the model may call, with strict arguments
  llm.py      the model client (Groq) and the no-model fallback
  loop.py     one question in, one answer out, with checks and a trace
  limits.py   per-visitor and daily caps that fit Groq's free tier
  tracing.py  JSON-line log and optional Langfuse traces

See docs/agent.md for how the pieces fit and how to run them.
"""
