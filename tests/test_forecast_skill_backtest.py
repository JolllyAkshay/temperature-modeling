"""
Unit tests for backtest_forecast_skill.py: the GEFS daily aggregation and the
lead bookkeeping of the forecast replay. No network, no trained model.

Run with:  pytest tests/test_forecast_skill_backtest.py -v
"""

import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import backtest_forecast_skill as bfs


# ---------------------------------------------------------------------------
# _gefs_daily
# ---------------------------------------------------------------------------

def _full_samples(max_lead, base=10.0):
    """Every sample leads 1..max_lead need; value encodes var and hour."""
    s = {}
    for fhour in range(24, 24 * max_lead + 25, 6):
        s[("TMP", fhour)] = base + fhour / 100
        s[("TMAX", fhour)] = base + 5 + fhour / 100
        s[("TMIN", fhour)] = base - 5 + fhour / 100
    return s


def test_gefs_daily_uses_the_utc_day_of_each_lead():
    out = bfs._gefs_daily(_full_samples(15), 15)
    assert sorted(out) == list(range(1, 16))

    # Lead 8 is forecast hours 192..216: TMP at 192/198/204/210,
    # TMAX/TMIN windows ending 198/204/210/216.
    mean, hi, lo = out[8]
    assert abs(mean - (10 + (192 + 198 + 204 + 210) / 4 / 100)) < 1e-9
    assert abs(hi - (15 + 216 / 100)) < 1e-9
    assert abs(lo - (5 + 198 / 100)) < 1e-9


def test_gefs_daily_drops_a_lead_with_any_missing_sample():
    s = _full_samples(15)
    del s[("TMAX", 24 * 9 + 24)]          # last max window of lead 9
    out = bfs._gefs_daily(s, 15)
    assert 9 not in out
    assert 8 in out and 10 in out


# ---------------------------------------------------------------------------
# _replay
# ---------------------------------------------------------------------------

class _EchoModel:
    """Predicts 'load' equal to the forecast temperature it was fed."""

    def predict_with_uncertainty(self, forecast_temps_c, forecast_hi_c,
                                 forecast_lo_c, gefs_spread_c, forecast_dates,
                                 recent_avg_temps_f=None, locations=None,
                                 weighted_avg_fn=None,
                                 recent_actual_loads_mw=None):
        label = locations[0]["label"]
        return [
            SimpleNamespace(valid_date=d, mean_load_mw=forecast_temps_c[label][i])
            for i, d in enumerate(forecast_dates)
        ]


def _code(issue, lead):
    """A distinct 'temperature' per (issue date, lead)."""
    return issue.toordinal() * 100 + lead


def test_replay_scores_each_target_at_the_lead_it_was_issued_with():
    loc = {"label": "X", "lat": 40.0, "lon": -75.0, "weight": 1.0}
    max_lead = 15
    issues = [date(2025, 1, 1) + timedelta(days=k) for k in range(5)]

    # wx[label][lead][target] -> (mean, max, min), keyed like run_iso builds it.
    series = {"analysis": {}}
    for lead in range(1, max_lead + 1):
        series[lead] = {t + timedelta(days=lead): (_code(t, lead),) * 3 for t in issues}
    wx = {"X": series}

    actual = {issues[0] + timedelta(days=k): 1.0 for k in range(40)}

    per_lead = bfs._replay(
        issues, wx, [loc], lambda m: 0.0, _EchoModel(), actual, max_lead,
        seed_loads=False, blend_analysis=lambda d: 50.0,
    )
    assert sorted(per_lead) == list(range(1, 16))
    for lead, pairs in per_lead.items():
        assert len(pairs) == len(issues)
        assert {p for p, _ in pairs} == {_code(t, lead) for t in issues}


def test_replay_skips_an_issue_missing_any_lead():
    loc = {"label": "X", "lat": 40.0, "lon": -75.0, "weight": 1.0}
    issues = [date(2025, 1, 1), date(2025, 1, 2)]
    series = {"analysis": {}}
    for lead in range(1, 16):
        series[lead] = {t + timedelta(days=lead): (1.0, 1.0, 1.0) for t in issues}
    del series[12][issues[1] + timedelta(days=12)]
    actual = {issues[0] + timedelta(days=k): 1.0 for k in range(40)}

    per_lead = bfs._replay(
        issues, {"X": series}, [loc], lambda m: 0.0, _EchoModel(), actual, 15,
        seed_loads=False, blend_analysis=lambda d: 50.0,
    )
    assert all(len(pairs) == 1 for pairs in per_lead.values())
