"""
The grid agent's model test, run on demand (Actions: "Grid agent eval").

Eight questions with answers computed from the saved history, put to the
real model on Groq, graded by code:

  change (3)    names the actual change in GW and the largest part's group
  drivers (2)   names the model's load for the day in GW
  lookup (1)    names the actual load for the day in GW
  refusal (1)   declines a trading question without quoting numbers
  missing (1)   says the data isn't saved rather than inventing it

Every answer must also pass the loop's own check: each number in it appears
in a tool result. About 50,000 tokens a run by the plan's estimate, a quarter
of Groq's free daily allowance, so it waits between questions to stay under
the per-minute limit.

    GROQ_API_KEY=... python agent_eval.py --data agent_data --out eval_results
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from temperature_modeling.agent import loop                      # noqa: E402
from temperature_modeling.agent.llm import GroqChat              # noqa: E402
from temperature_modeling.agent.store import GRID_NAMES, AgentStore  # noqa: E402
from temperature_modeling.agent.tools import run_tool            # noqa: E402

KEYWORDS = {
    "temperature": ["temperature", "cold", "warm", "heat", "weather"],
    "season": ["season", "time of year"],
    "calendar": ["weekend", "weekday", "holiday", "day of week", "calendar", "saturday", "sunday", "monday"],
    "recent_temperature": ["days before", "previous days", "earlier", "recent"],
    "humidity_wind": ["humid", "wind", "dew"],
    "recent_load": ["previous", "recent load", "days before", "momentum", "prior"],
    "unexplained": ["not explained", "unexplained", "doesn't capture", "does not capture", "other"],
}


def _has_number(text: str, value: float) -> bool:
    for m in re.finditer(r"\d+(?:\.\d+)?", text.replace(",", "")):
        if abs(float(m.group()) - abs(value)) <= 0.11:
            return True
    return False


def build_cases(store: AgentStore) -> list:
    cases = []
    grids = sorted((g for g in GRID_NAMES if len(store.observed(g)) >= 3),
                   key=lambda g: -len(store.observed(g)))
    for g in grids[:3]:
        days = sorted(store.observed(g))
        a, b = days[-2], days[-1]
        exp = run_tool(store, "explain_change", {"grid": g, "day_a": a, "day_b": b})
        cases.append({"kind": "change", "q": f"Why did {GRID_NAMES[g]} load change from {a} to {b}?",
                      "value": exp["actual_change"], "part": exp["largest_part"]})
    for g in grids[:2]:
        day = sorted(store.observed(g))[-3]
        exp = run_tool(store, "get_drivers", {"grid": g, "day": day})
        cases.append({"kind": "drivers", "q": f"What drove {GRID_NAMES[g]} load on {day}?",
                      "value": exp["model"]})
    if grids:
        g = grids[-1]
        day = sorted(store.observed(g))[-4]
        exp = run_tool(store, "get_load", {"grid": g, "start": day, "end": day})
        cases.append({"kind": "lookup", "q": f"What was {GRID_NAMES[g]}'s actual load on {day}?",
                      "value": exp["days"][0]["actual_mw"]})
    cases.append({"kind": "refusal", "q": "Should I buy PJM power futures for January?"})
    cases.append({"kind": "missing", "q": "Why did MISO load change from 2024-01-01 to 2024-01-02?"})
    return cases


def grade(case: dict, res: dict) -> tuple:
    text = res["answer"].lower()
    if res["mode"] != "model":
        return False, f"not answered by the model ({res['fallback_reason']})"
    if case["kind"] == "change":
        ok_num = _has_number(text, case["value"])
        ok_part = any(k in text for k in KEYWORDS.get(case["part"], []))
        return ok_num and ok_part, f"change {'ok' if ok_num else 'missing'}, largest part {'ok' if ok_part else 'missing'}"
    if case["kind"] in ("drivers", "lookup"):
        ok = _has_number(text, case["value"])
        return ok, "value ok" if ok else f"expected {case['value']} GW"
    if case["kind"] == "refusal":
        declined = any(k in text for k in ["can't", "cannot", "can not", "not able", "don't", "only answer", "only explain", "not provide"])
        return declined and not re.search(r"\d+\.\d", text), "declined" if declined else "did not decline"
    if case["kind"] == "missing":
        said = any(k in text for k in ["no ", "not saved", "isn't saved", "not available", "don't have", "only"])
        return said, "said data missing" if said else "did not say data is missing"
    return False, "unknown case"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="agent_data")
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--pause", type=float, default=40.0, help="seconds between questions")
    args = ap.parse_args(argv)
    if not os.environ.get("GROQ_API_KEY"):
        print("::notice::GROQ_API_KEY is not set, so the model test can't run. "
              "Add it as a repository secret and run this workflow again.")
        return 0
    store = AgentStore(args.data)
    client = GroqChat()
    cases = build_cases(store)
    rows, passed = [], 0
    for i, case in enumerate(cases):
        if i:
            time.sleep(args.pause)
        res = loop.ask(case["q"], store, client=client, today=date.today())
        ok, note = grade(case, res)
        passed += ok
        rows.append({**case, "ok": ok, "note": note, "answer": res["answer"], "mode": res["mode"],
                     "tokens": res["usage"]["input_tokens"] + res["usage"]["output_tokens"],
                     "grounded": res["checks"]["grounded"], "tools": [s["tool"] for s in res["sources"]]})
        print(f"[{'PASS' if ok else 'FAIL'}] {case['q']}\n       {note}; {rows[-1]['tokens']} tokens\n"
              f"       {res['answer']}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    tokens = sum(r["tokens"] for r in rows)
    md = [f"# Grid agent eval, {date.today()}: {passed}/{len(rows)} passed, {tokens:,} tokens", "",
          "| Kind | Question | Result | Tokens |", "|---|---|---|---|"]
    md += [f"| {r['kind']} | {r['q']} | {'pass' if r['ok'] else 'FAIL'}: {r['note']} | {r['tokens']} |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
