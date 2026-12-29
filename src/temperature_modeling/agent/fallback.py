"""
An answer written from the tools without a model.

Used when the model can't be called (no key, Groq's free limit reached, an
error) or its answer quotes a number no tool returned. It handles the two
milestone-1 questions: why load changed between two days, and what drove one
day. The answer says it was written without the model.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import List, Optional, Tuple

from .drivers import GROUP_LABELS
from .store import GRID_NAMES
from .tools import run_tool

_GRID_WORDS = [
    ("isone", r"\biso[- ]?ne\b|\bnew england\b|\bisone\b"),
    ("nyiso", r"\bnyiso\b|\bnew york\b"),
    ("caiso", r"\bcaiso\b|\bcalifornia\b"),
    ("ercot", r"\bercot\b|\btexas\b"),
    ("miso", r"\bmiso\b|\bmidcontinent\b"),
    ("spp", r"\bspp\b|\bsouthwest power pool\b"),
    ("pjm", r"\bpjm\b"),
]
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
LABELS = {**GROUP_LABELS, "unexplained": "something the model doesn't capture"}


def find_grid(q: str) -> Optional[str]:
    ql = q.lower()
    for g, pat in _GRID_WORDS:
        if re.search(pat, ql):
            return g
    return None


def find_days(q: str, today: date) -> List[str]:
    """Dates mentioned in the question, in the order they appear."""
    ql = q.lower()
    found: List[Tuple[int, date]] = []
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", ql):
        try:
            found.append((m.start(), date(int(m[1]), int(m[2]), int(m[3]))))
        except ValueError:
            pass
    for m in re.finditer(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})\b", ql):
        try:
            d = date(today.year, _MONTHS[m[1]], int(m[2]))
            if d > today:
                d = date(today.year - 1, d.month, d.day)
            found.append((m.start(), d))
        except ValueError:
            pass
    for m in re.finditer(r"\bday before yesterday\b", ql):
        found.append((m.start(), today - timedelta(days=2)))
    for m in re.finditer(r"(?<!before )\byesterday\b", ql):
        found.append((m.start(), today - timedelta(days=1)))
    for m in re.finditer(r"\btoday\b", ql):
        found.append((m.start(), today))
    for m in re.finditer(r"\btomorrow\b", ql):
        found.append((m.start(), today + timedelta(days=1)))
    for m in re.finditer(r"\b(" + "|".join(_WEEKDAYS) + r")\b", ql):
        wd = _WEEKDAYS.index(m[1])
        back = (today.weekday() - wd) % 7 or 7     # the last one before today
        found.append((m.start(), today - timedelta(days=back)))
    out = []
    for _, d in sorted(found, key=lambda t: t[0]):
        s = d.isoformat()
        if s not in out:
            out.append(s)
    return out


def _signed(x: float) -> str:
    return f"+{x:.1f}" if x > 0 else f"{x:.1f}"


def answer(store, question: str, today: date) -> dict:
    """{"answer", "tool_calls": [{"name", "args", "result"}]}"""
    grid, days = find_grid(question), find_days(question, today)
    calls = []

    def call(name, args):
        res = run_tool(store, name, args)
        calls.append({"name": name, "args": args, "result": res})
        return res

    if not grid:
        return {"answer": "Which grid do you mean? I can answer for PJM, CAISO, ERCOT, "
                          "MISO, NYISO, ISO-NE and SPP.", "tool_calls": calls}
    name = GRID_NAMES[grid]
    if len(days) >= 2:
        a, b = sorted(days[:2])
        r = call("explain_change", {"grid": grid, "day_a": a, "day_b": b})
        if "error" in r:
            return {"answer": f"I can't compare those days for {name}: {r['error']}.",
                    "tool_calls": calls}
        parts = sorted(r["parts_of_change"].items(), key=lambda kv: abs(kv[1]), reverse=True)
        top = [p for p in parts if abs(p[1]) >= 0.1][:2] or parts[:1]
        direction = "up" if r["actual_change"] > 0 else "down" if r["actual_change"] < 0 else "flat"
        lead = (f"{name} load was {r['actual_b']:.1f} GW on {b}, {direction} "
                f"{abs(r['actual_change']):.1f} GW from {r['actual_a']:.1f} GW on {a}.")
        why = " The largest part was " + LABELS[top[0][0]].lower() + f" ({_signed(top[0][1])} GW)"
        if len(top) > 1:
            why += ", then " + LABELS[top[1][0]].lower() + f" ({_signed(top[1][1])} GW)"
        return {"answer": lead + why + ".", "tool_calls": calls}
    if len(days) == 1:
        r = call("get_drivers", {"grid": grid, "day": days[0]})
        if "error" in r:
            return {"answer": f"I don't have that day for {name}: {r['error']}.", "tool_calls": calls}
        total = r.get("model") if r.get("model") is not None else r.get("forecast")
        top = sorted(r["drivers"].items(), key=lambda kv: abs(kv[1] or 0), reverse=True)[:2]
        text = (f"The model puts {name} load at {total:.1f} GW on {days[0]}. The biggest pushes "
                f"were {LABELS[top[0][0]].lower()} ({_signed(top[0][1])} GW) and "
                f"{LABELS[top[1][0]].lower()} ({_signed(top[1][1])} GW).")
        if r.get("actual") is not None:
            text += f" Actual load was {r['actual']:.1f} GW."
        return {"answer": text, "tool_calls": calls}
    return {"answer": f"Which days do you mean for {name}? For example: \"Why was {name} load "
                      f"higher yesterday than the day before?\"", "tool_calls": calls}
