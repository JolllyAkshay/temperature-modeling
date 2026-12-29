"""
The grid agent's tool tests: known answers from a small fixed history
(tests/fixtures/agent_data), no model and no network. These run on every
pull request and gate the merge; the model itself is tested on demand by
agent_eval.py, which needs GROQ_API_KEY.
"""

import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from temperature_modeling.agent import drivers, fallback, guard, loop  # noqa: E402
from temperature_modeling.agent.limits import Limits  # noqa: E402
from temperature_modeling.agent.store import AgentStore  # noqa: E402
from temperature_modeling.agent.tools import run_tool  # noqa: E402
from temperature_modeling.agent import tracing  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "agent_data"
TODAY = date(2026, 12, 20)


@pytest.fixture
def store():
    return AgentStore(FIX)


# ---------------------------------------------------------------- tools ----

def test_get_load_gw_rounded(store):
    r = run_tool(store, "get_load", {"grid": "pjm", "start": "2026-12-15", "end": "2026-12-16"})
    assert r["unit"] == "GW" and len(r["days"]) == 2
    day = r["days"][0]
    assert day["date"] == "2026-12-15"
    assert day["actual_mw"] == round(store.observed("pjm")["2026-12-15"]["actual_mw"] / 1000, 1)
    assert day["ours_day_ahead_mw"] is not None and day["operator_day_ahead_mw"] is not None


def test_get_load_range_capped(store):
    r = run_tool(store, "get_load", {"grid": "pjm", "start": "2026-10-01", "end": "2026-12-16"})
    assert "at most 31 days" in r["error"]


def test_get_load_unknown_grid_lists_grids(store):
    r = run_tool(store, "get_load", {"grid": "texas", "start": "2026-12-15", "end": "2026-12-16"})
    assert "unknown grid" in r["error"] and "ercot" in r["error"]


def test_get_load_dates_swapped(store):
    r = run_tool(store, "get_load", {"grid": "pjm", "start": "2026-12-16", "end": "2026-12-15"})
    assert [d["date"] for d in r["days"]] == ["2026-12-15", "2026-12-16"]


def test_get_load_no_data_says_saved_range(store):
    r = run_tool(store, "get_load", {"grid": "pjm", "start": "2026-01-01", "end": "2026-01-05"})
    assert "2026-12-10 to 2026-12-19" in r["error"]


def test_get_drivers_observed_adds_up(store):
    r = run_tool(store, "get_drivers", {"grid": "pjm", "day": "2026-12-14"})
    assert r["basis"].startswith("the model run on that day's observed weather")
    assert abs(r["base"] + sum(r["drivers"].values()) - r["model"]) <= 0.4
    assert r["weather_f_mph"]["avg_f"] == 22


def test_get_drivers_forecast_day(store):
    r = run_tool(store, "get_drivers", {"grid": "ercot", "day": "2026-12-22"})
    assert "forecast issued 2026-12-20" in r["basis"]
    assert abs(r["model_before_level_fix"] + r["level_fix"] - r["forecast"]) <= 0.2


def test_get_drivers_missing_day(store):
    r = run_tool(store, "get_drivers", {"grid": "miso", "day": "2026-12-14"})
    assert "no drivers saved for MISO" in r["error"]


def test_explain_change_parts_add_up(store):
    r = run_tool(store, "explain_change", {"grid": "pjm", "day_a": "2026-12-11", "day_b": "2026-12-12"})
    assert round(sum(r["parts_of_change"].values()), 1) == r["actual_change"]
    assert r["actual_change"] == round(r["actual_b"] - r["actual_a"], 1)


def test_explain_change_largest_part(store):
    # Dec 12 2026 is a Saturday: the weekend drop beats the colder weather.
    r = run_tool(store, "explain_change", {"grid": "pjm", "day_a": "2026-12-11", "day_b": "2026-12-12"})
    assert r["largest_part"] == "calendar"
    assert r["parts_of_change"]["calendar"] == -7.5
    assert r["parts_of_change"]["temperature"] == 0.9


def test_explain_change_same_day(store):
    r = run_tool(store, "explain_change", {"grid": "pjm", "day_a": "2026-12-11", "day_b": "2026-12-11"})
    assert "must differ" in r["error"]


def test_explain_change_order_normalised(store):
    a = run_tool(store, "explain_change", {"grid": "pjm", "day_a": "2026-12-15", "day_b": "2026-12-14"})
    assert (a["day_a"], a["day_b"]) == ("2026-12-14", "2026-12-15")


def test_explain_change_missing_day(store):
    r = run_tool(store, "explain_change", {"grid": "pjm", "day_a": "2026-11-01", "day_b": "2026-12-12"})
    assert "2026-11-01" in r["error"] and "2026-12-10 to 2026-12-19" in r["error"]


def test_unknown_tool_and_extra_args(store):
    assert "unknown tool" in run_tool(store, "get_prices", {})["error"]
    r = run_tool(store, "get_drivers", {"grid": "pjm", "day": "2026-12-14", "hour": 5})
    assert "unexpected arguments" in r["error"]


def test_bad_date(store):
    r = run_tool(store, "get_drivers", {"grid": "pjm", "day": "Dec 14"})
    assert "YYYY" in r["error"] or "date like" in r["error"]


# ---------------------------------------------------------------- guard ----

def test_ungrounded_number_caught():
    res = [{"actual_change": 2.1, "actual_a": 96.5}]
    assert guard.ungrounded("Load rose 2.1 GW from 96.5 GW, mostly cold (+5.4 GW).", res) == ["+5.4"]


def test_grounded_allows_dates_rounding_and_sign():
    res = [{"actual_change": -2.14, "actual_b": 101.26, "day_b": "2026-12-12"}]
    text = "On Dec 12 2026 (2026-12-12) load fell 2.14 GW to 101.3 GW across 3 grids."
    assert guard.ungrounded(text, res) == []


def test_question_limits():
    with pytest.raises(ValueError):
        guard.check_question("   ")
    with pytest.raises(ValueError):
        guard.check_question("x" * 501)


# ------------------------------------------------------------- fallback ----

def test_find_days_and_grid():
    q = "Why was PJM higher yesterday than Friday?"
    assert fallback.find_grid(q) == "pjm"
    # Dec 20 2026 is a Sunday: yesterday is Sat Dec 19, last Friday Dec 18.
    assert fallback.find_days(q, TODAY) == ["2026-12-19", "2026-12-18"]
    assert fallback.find_days("ERCOT on Dec 14 vs 2026-12-15", TODAY) == ["2026-12-14", "2026-12-15"]


def test_fallback_answer_is_grounded(store):
    fb = fallback.answer(store, "Why did PJM load change from Dec 11 to Dec 12?", TODAY)
    assert "PJM load was" in fb["answer"] and "day of week and holidays" in fb["answer"]
    assert guard.ungrounded(fb["answer"], [c["result"] for c in fb["tool_calls"]]) == []


# ----------------------------------------------------------------- loop ----

class FakeClient:
    """Plays a scripted model: one tool call, then a final answer."""
    model = "fake"
    available = True

    def __init__(self, final):
        self.final, self.calls = final, 0

    def complete(self, messages, tools=None, tool_choice="auto", max_tokens=700):
        self.calls += 1
        if self.calls == 1:
            args = json.dumps({"grid": "pjm", "day_a": "2026-12-11", "day_b": "2026-12-12"})
            return {"content": "", "tool_calls": [{"id": "c1", "name": "explain_change", "arguments": args}],
                    "usage": {"input_tokens": 1200, "output_tokens": 40}, "ms": 5,
                    "assistant_message": {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "explain_change", "arguments": args}}]}}
        assert messages[-1]["role"] == "tool"
        return {"content": self.final, "tool_calls": [], "usage": {"input_tokens": 1500, "output_tokens": 60},
                "ms": 5, "assistant_message": {"role": "assistant", "content": self.final}}


def test_loop_model_answer(store, tmp_path):
    log = tracing.TraceLog(tmp_path / "log.jsonl")
    c = FakeClient("PJM load fell 6.4 GW on 2026-12-12 to 91.3 GW, mostly the weekend (-7.5 GW).")
    r = loop.ask("Why did PJM fall on Dec 12?", store, client=c, today=TODAY, trace_log=log)
    assert r["mode"] == "model" and r["sources"][0]["tool"] == "explain_change"
    assert r["usage"]["input_tokens"] == 2700
    rec = log.get(r["id"])
    assert [s["type"] for s in rec["steps"]] == ["model", "tool", "model"]


def test_loop_invented_number_falls_back(store):
    c = FakeClient("PJM load fell 12.9 GW on 2026-12-12.")
    r = loop.ask("Why did PJM load change from Dec 11 to Dec 12?", store, client=c, today=TODAY)
    assert r["mode"] == "fallback" and r["fallback_reason"] == "ungrounded_numbers"
    assert r["checks"]["grounded"] is False and "12.9" in r["checks"]["ungrounded"]


def test_loop_without_model(store):
    r = loop.ask("Why did PJM load change from Dec 11 to Dec 12?", store, client=None, today=TODAY)
    assert r["mode"] == "fallback" and r["fallback_reason"] == "no_model"
    assert "PJM load was" in r["answer"]


def test_loop_respects_visitor_limit(store):
    lim = Limits(per_visitor=1, per_day=10, tokens_per_minute=100000)
    c = FakeClient("PJM load fell 6.4 GW on 2026-12-12.")
    loop.ask("Why did PJM fall on Dec 12?", store, client=c, limits=lim, visitor="v", today=TODAY)
    r2 = loop.ask("Why did PJM load change from Dec 11 to Dec 12?", store, client=FakeClient("x"),
                  limits=lim, visitor="v", today=TODAY)
    assert r2["mode"] == "fallback" and r2["fallback_reason"] == "visitor_limit"


# --------------------------------------------------------------- limits ----

def test_limits_token_window():
    now = [1000.0]
    lim = Limits(per_visitor=5, per_day=5, tokens_per_minute=8000, clock=lambda: now[0])
    lim.spend(6000)
    assert lim.wait_for_room(6000, max_wait=0, sleep=lambda s: None) is False
    now[0] += 61
    assert lim.wait_for_room(6000, max_wait=0, sleep=lambda s: None) is True
    for _ in range(5):
        assert lim.allow_model("a")[0] is True
    assert lim.allow_model("b") == (False, "daily_limit")


# -------------------------------------------------------------- tracing ----

def test_otlp_shape_and_off_without_keys(monkeypatch):
    rec = {"id": "x", "question": "q", "answer": "a", "mode": "model", "model": "m",
           "ms": 120, "started_ns": 1_700_000_000_000_000_000, "visitor": "v", "checks": {},
           "steps": [{"type": "model", "at_ms": 0, "ms": 50, "input_tokens": 10, "output_tokens": 2, "output": ""},
                     {"type": "tool", "name": "get_load", "args": {}, "result": {}, "at_ms": 60, "ms": 1}]}
    body = tracing.build_otlp(rec)
    spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert [s["name"] for s in spans] == ["ask", "model", "get_load"]
    assert all(s["traceId"] == spans[0]["traceId"] for s in spans)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    sent = []
    tracing.send_langfuse(rec, post=lambda *a, **k: sent.append(1))
    assert sent == []


# --------------------------------------------------------------- drivers ---

class FakeModel:
    def explain_prediction(self, feats):
        return [1.0] * 34 + [50000.0]


def test_group_contributions_cover_all_features():
    g = drivers.group_contributions(FakeModel(), [0.0] * 34)
    assert sum(g["drivers"].values()) == 34.0 and g["raw_mw"] == 50034.0
    covered = sorted(i for idx in drivers.GROUPS.values() for i in idx)
    assert covered == list(range(34))


def test_run_record_level_fix():
    rec = drivers.run_record("pjm", "t", [{"date": "d", "mean_raw_mw": 100000.0}],
                             {"factor": 1.02, "days": 20}, ["gfs"])
    assert rec["days"][0]["mean_mw"] == 102000.0 and rec["days"][0]["level_mw"] == 2000.0


def test_fallback_reads_tomorrow():
    from datetime import date
    from temperature_modeling.agent.fallback import find_days
    assert find_days("What is driving ERCOT load tomorrow?", date(2026, 12, 29)) == ["2026-12-30"]
