"""
One question in, one answer out.

  1. check the question (guard.check_question)
  2. if the model may be used (limits) and is set up, let it call tools for
     at most MAX_TOOL_ROUNDS rounds, then answer
  3. check every number in the answer against the tool results; if any
     isn't there, or the model can't be reached, answer from the tools
     without the model (fallback.py)
  4. return the answer with the tool calls behind it, and log the trace

The result's "mode" says which path answered: "model" or "fallback".
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import date
from typing import Optional

from . import fallback, guard
from .llm import ModelUnavailable, parse_args
from .store import GRIDS, GRID_NAMES, AgentStore
from .tools import TOOL_SPECS, run_tool

MAX_TOOL_ROUNDS = 2
TOKEN_ESTIMATE = 6000          # tokens one question is expected to use
MAX_HISTORY_TURNS = 6

SYSTEM = """You explain daily electricity load on 7 US grids ({grids}) for a forecasting project.
Today is {today}. Saved observed days run {first} to {last}; forecasts run ahead from the latest refresh.
Rules:
- Use the tools for every number. Never guess or compute numbers yourself; the tools already give changes and parts.
- Answer in 2 or 3 plain sentences with the numbers in GW and the dates.
- If the data isn't saved, say so and say which days are.
- Prices, trading, investment and anything not about grid load: decline in one sentence.
- Dates go to tools as YYYY-MM-DD. "Yesterday" is the day before today."""


def _system(store: AgentStore, today: date) -> str:
    firsts, lasts = [], []
    for g in GRIDS:
        c = store.coverage(g)
        if c["observed_first"]:
            firsts.append(c["observed_first"])
            lasts.append(c["observed_last"])
    return SYSTEM.format(grids=", ".join(GRID_NAMES[g] for g in GRIDS), today=today.isoformat(),
                         first=min(firsts) if firsts else "none", last=max(lasts) if lasts else "none")


def _compact(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


def ask(question: str, store: AgentStore, client=None, limits=None, visitor: str = "anon",
        history: Optional[list] = None, today: Optional[date] = None, trace_log=None) -> dict:
    today = today or date.today()
    t0 = time.time()
    rid = uuid.uuid4().hex[:16]
    q = guard.check_question(question)     # raises ValueError for the API to return

    steps, tool_results, usage = [], [], {"input_tokens": 0, "output_tokens": 0}
    mode, answer, why_fallback = "fallback", "", ""

    use_model = client is not None and getattr(client, "available", False)
    if not use_model:
        why_fallback = "no_model"
    elif limits is not None:
        ok, why = limits.allow_model(visitor)
        if not ok:
            use_model, why_fallback = False, why
        elif not limits.wait_for_room(TOKEN_ESTIMATE):
            use_model, why_fallback = False, "busy"

    if use_model:
        messages = [{"role": "system", "content": _system(store, today)}]
        for turn in (history or [])[-MAX_HISTORY_TURNS:]:
            if turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str):
                messages.append({"role": turn["role"], "content": turn["content"][:guard.MAX_QUESTION_CHARS * 2]})
        messages.append({"role": "user", "content": q})
        try:
            for rnd in range(MAX_TOOL_ROUNDS + 1):
                last = rnd == MAX_TOOL_ROUNDS
                at = int((time.time() - t0) * 1000)
                out = client.complete(messages, tools=TOOL_SPECS, tool_choice="none" if last else "auto")
                usage["input_tokens"] += out["usage"]["input_tokens"]
                usage["output_tokens"] += out["usage"]["output_tokens"]
                if limits is not None:
                    limits.spend(out["usage"]["input_tokens"] + out["usage"]["output_tokens"])
                steps.append({"type": "model", "at_ms": at, "ms": out["ms"],
                              "input_tokens": out["usage"]["input_tokens"],
                              "output_tokens": out["usage"]["output_tokens"],
                              "output": out["content"][:2000]})
                if not out["tool_calls"] or last:
                    answer = out["content"]
                    break
                messages.append(out["assistant_message"])
                for call in out["tool_calls"]:
                    args = parse_args(call["arguments"])
                    t1 = time.time()
                    res = run_tool(store, call["name"], args)
                    steps.append({"type": "tool", "name": call["name"], "args": args,
                                  "result": res, "at_ms": int((t1 - t0) * 1000),
                                  "ms": int((time.time() - t1) * 1000)})
                    tool_results.append(res)
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "name": call["name"], "content": _compact(res)})
            if answer:
                bad = guard.ungrounded(answer, tool_results)
                if bad:
                    why_fallback = "ungrounded_numbers"
                    checks_bad = bad
                else:
                    mode = "model"
            else:
                why_fallback = "empty_answer"
        except ModelUnavailable as exc:
            why_fallback = f"model_error: {exc}"

    checks = {"grounded": True, "ungrounded": []}
    if mode != "model":
        if why_fallback == "ungrounded_numbers":
            checks = {"grounded": False, "ungrounded": checks_bad, "model_answer": answer}
        fb = fallback.answer(store, q, today)
        answer = fb["answer"]
        for c in fb["tool_calls"]:
            steps.append({"type": "tool", "name": c["name"], "args": c["args"],
                          "result": c["result"], "at_ms": int((time.time() - t0) * 1000), "ms": 0})
            tool_results.append(c["result"])

    result = {
        "id": rid,
        "question": q,
        "answer": answer,
        "mode": mode,
        "fallback_reason": why_fallback if mode != "model" else "",
        "model": getattr(client, "model", None) if mode == "model" else None,
        "sources": [{"tool": s["name"], "args": s["args"],
                     "ok": "error" not in (s.get("result") or {})}
                    for s in steps if s["type"] == "tool"],
        "usage": usage,
        "checks": checks,
        "ms": int((time.time() - t0) * 1000),
    }
    if trace_log is not None:
        trace_log.write({**result, "visitor": visitor, "steps": steps,
                         "started_ns": int(t0 * 1e9), "today": today.isoformat()})
    return result
