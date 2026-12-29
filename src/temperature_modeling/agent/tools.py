"""
The functions the model may call. Each takes checked arguments and returns a
small dict in GW, rounded, so a question stays inside Groq's free per-minute
token limit. The arithmetic happens here, never in the model.

An argument the tool can't use comes back as {"error": "..."} with what would
work, so the model can correct itself in one more round.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Callable, Dict, Optional

from .drivers import GROUP_LABELS
from .store import GRIDS, GRID_NAMES, AgentStore

MAX_RANGE_DAYS = 31
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def gw(mw) -> Optional[float]:
    return round(mw / 1000, 1) if mw is not None else None


class ToolError(ValueError):
    pass


def _grid(v) -> str:
    g = str(v or "").strip().lower().replace("-", "").replace(" ", "")
    if g not in GRIDS:
        raise ToolError(f"unknown grid {v!r}; use one of {', '.join(GRIDS)}")
    return g


def _day(v, name: str) -> str:
    s = str(v or "").strip()
    if not _DATE.match(s):
        raise ToolError(f"{name} must be a date like 2026-12-18, got {v!r}")
    try:
        date.fromisoformat(s)
    except ValueError:
        raise ToolError(f"{name} {s!r} is not a real date")
    return s


# --------------------------------------------------------------------------
# Tool schemas (OpenAI/Groq function-calling format)
# --------------------------------------------------------------------------

_GRID_PROP = {"type": "string", "enum": list(GRIDS),
              "description": "Grid: pjm, caiso, ercot, miso, nyiso, isone or spp."}
_DATE_PROP = {"type": "string", "description": "Date as YYYY-MM-DD."}

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "get_load",
        "description": "Daily load in GW for a grid between two dates (at most 31 days): "
                       "actual, our day-ahead forecast, the grid operator's day-ahead "
                       "forecast, and the latest forecast for days ahead.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "required": ["grid", "start", "end"],
                       "properties": {"grid": _GRID_PROP, "start": _DATE_PROP, "end": _DATE_PROP}},
    }},
    {"type": "function", "function": {
        "name": "get_drivers",
        "description": "What pushed the model's load for one day up or down, in GW. For a "
                       "past day, from that day's observed weather; for a day ahead, from "
                       "the latest forecast. Includes the weather used.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "required": ["grid", "day"],
                       "properties": {"grid": _GRID_PROP, "day": _DATE_PROP}},
    }},
    {"type": "function", "function": {
        "name": "explain_change",
        "description": "Why actual load changed between two past days: the actual change in "
                       "GW split into weather, calendar, recent load and an unexplained part.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "required": ["grid", "day_a", "day_b"],
                       "properties": {"grid": _GRID_PROP,
                                      "day_a": {**_DATE_PROP, "description": "The earlier day, YYYY-MM-DD."},
                                      "day_b": {**_DATE_PROP, "description": "The later day, YYYY-MM-DD."}}},
    }},
]


# --------------------------------------------------------------------------
# Implementations
# --------------------------------------------------------------------------

def _drivers_gw(rec: dict) -> Dict[str, float]:
    return {k: gw(v) for k, v in (rec.get("drivers") or {}).items()}


def _weather(rec: dict) -> dict:
    w = rec.get("weather") or {}
    return {k: v for k, v in w.items() if v is not None}


def get_load(store: AgentStore, grid, start, end) -> dict:
    g, a, b = _grid(grid), _day(start, "start"), _day(end, "end")
    if a > b:
        a, b = b, a
    if (date.fromisoformat(b) - date.fromisoformat(a)).days >= MAX_RANGE_DAYS:
        raise ToolError(f"at most {MAX_RANGE_DAYS} days per call")
    rows = store.series(g, a, b)
    if not rows:
        cov = store.coverage(g)
        raise ToolError(f"no load saved for {GRID_NAMES[g]} from {a} to {b}; "
                        f"saved days run {cov['observed_first']} to {cov['observed_last']}")
    return {"grid": GRID_NAMES[g], "unit": "GW", "days": [
        {k: (gw(v) if k.endswith("_mw") else v) for k, v in r.items()} for r in rows]}


def get_drivers(store: AgentStore, grid, day) -> dict:
    g, d = _grid(grid), _day(day, "day")
    obs = store.observed(g).get(d)
    if obs and obs.get("drivers"):
        return {
            "grid": GRID_NAMES[g], "day": d, "unit": "GW",
            "basis": "the model run on that day's observed weather and the actual load before it",
            "actual": gw(obs.get("actual_mw")),
            "model": gw(obs.get("predicted_mw")),
            "base": gw(obs.get("base_mw")),
            "drivers": _drivers_gw(obs),
            "weather_f_mph": _weather(obs),
        }
    fc = store.forecast_day(g, d)
    if fc and fc.get("drivers"):
        return {
            "grid": GRID_NAMES[g], "day": d, "unit": "GW",
            "basis": f"the forecast issued {fc.get('issued_at')}",
            "forecast": gw(fc.get("mean_mw")),
            "model_before_level_fix": gw(fc.get("mean_raw_mw")),
            "level_fix": gw(fc.get("level_mw")),
            "base": gw(fc.get("base_mw")),
            "drivers": _drivers_gw(fc),
            "weather_f_mph": _weather(fc),
        }
    cov = store.coverage(g)
    raise ToolError(f"no drivers saved for {GRID_NAMES[g]} on {d}; observed days run "
                    f"{cov['observed_first']} to {cov['observed_last']}, latest forecast "
                    f"issued {cov['latest_run']}")


def explain_change(store: AgentStore, grid, day_a, day_b) -> dict:
    g, a, b = _grid(grid), _day(day_a, "day_a"), _day(day_b, "day_b")
    if a == b:
        raise ToolError("day_a and day_b must differ")
    if a > b:
        a, b = b, a
    obs = store.observed(g)
    missing = [d for d in (a, b) if not (obs.get(d) or {}).get("drivers")]
    if missing:
        cov = store.coverage(g)
        raise ToolError(f"no observed day saved for {GRID_NAMES[g]} on {', '.join(missing)}; "
                        f"saved days run {cov['observed_first']} to {cov['observed_last']}")
    ra, rb = obs[a], obs[b]
    da, db = ra["drivers"], rb["drivers"]
    parts = {k: round((db.get(k, 0) - da.get(k, 0)) / 1000, 1) for k in GROUP_LABELS}
    # Work in the rounded GW the answer will quote, so the parts add up to the
    # change exactly and a reader can check the sum.
    actual_a, actual_b = gw(ra["actual_mw"]), gw(rb["actual_mw"])
    actual_change = round(actual_b - actual_a, 1)
    parts["unexplained"] = round(actual_change - sum(parts.values()), 1)
    ranked = sorted(parts.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return {
        "grid": GRID_NAMES[g], "unit": "GW", "day_a": a, "day_b": b,
        "actual_a": actual_a, "actual_b": actual_b,
        "actual_change": actual_change,
        "parts_of_change": parts,
        "largest_part": ranked[0][0],
        "weather_a_f_mph": _weather(ra), "weather_b_f_mph": _weather(rb),
        "labels": {**GROUP_LABELS, "unexplained": "Not explained by the model"},
    }


TOOLS: Dict[str, Callable] = {
    "get_load": get_load,
    "get_drivers": get_drivers,
    "explain_change": explain_change,
}
_ARGS = {s["function"]["name"]: set(s["function"]["parameters"]["properties"]) for s in TOOL_SPECS}


def run_tool(store: AgentStore, name: str, args: dict) -> dict:
    """Run one tool; errors come back as {"error": ...}, never raise."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}; tools are {', '.join(TOOLS)}"}
    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}
    extra = set(args) - _ARGS[name]
    if extra:
        return {"error": f"unexpected arguments {sorted(extra)} for {name}"}
    try:
        return TOOLS[name](store, **args)
    except ToolError as exc:
        return {"error": str(exc)}
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
