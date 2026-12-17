"""
Tests for the live forecast's load-level correction.

Run with:  pytest tests/test_level_correction.py -v
"""

import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from temperature_modeling import level_correction as lc
from temperature_modeling.models import LoadForecast, LoadObservation
from temperature_modeling.pjm_load import compute_hdd_cdd

TODAY = date(2026, 12, 17)
LOCS = [{"label": "A", "weight": 0.6, "lat": 0, "lon": 0},
        {"label": "B", "weight": 0.4, "lat": 0, "lon": 0}]


def wavg(c_map):
    tw = sum(l["weight"] for l in LOCS if l["label"] in c_map)
    c = sum(l["weight"] * c_map[l["label"]] for l in LOCS if l["label"] in c_map) / tw
    return c * 9 / 5 + 32


def weather(days_back=45, temp_c=5.0):
    out = {}
    for loc in LOCS:
        out[loc["label"]] = {
            TODAY - timedelta(days=k): {"hi_c": temp_c + 4, "lo_c": temp_c - 4,
                                        "apparent_hi_c": temp_c + 3, "dewpoint_c": temp_c - 6,
                                        "wind_kph": 15.0}
            for k in range(1, days_back + 1)
        }
    return out


def actuals(gw, days_back=45):
    return {(TODAY - timedelta(days=k)).isoformat(): gw for k in range(1, days_back + 1)}


class StubModel:
    """predict_with_uncertainty returns a fixed mean and records its inputs."""

    def __init__(self, mean_mw=50_000.0):
        self.mean_mw = mean_mw
        self.calls = []

    def predict_with_uncertainty(self, **kw):
        self.calls.append(kw)
        d = kw["forecast_dates"][0]
        return [LoadForecast(d, 1, self.mean_mw, self.mean_mw * 0.95,
                             self.mean_mw * 1.05, 10.0, 0.0, 41.0)]


def test_factor_is_actual_over_predicted():
    m = StubModel(50_000)
    info = lc.compute_factor(m, weather(), actuals(51.0), LOCS, wavg, TODAY)
    assert info["days"] == lc.WINDOW_DAYS
    assert info["factor"] == pytest.approx(1.02)
    assert not info["clamped"]
    assert info["window_end"] == (TODAY - timedelta(days=lc.END_LAG_DAYS)).isoformat()


def test_one_day_inputs_line_up():
    m = StubModel()
    act = {(TODAY - timedelta(days=k)).isoformat(): 40.0 + k for k in range(1, 46)}
    lc.compute_factor(m, weather(), act, LOCS, wavg, TODAY)
    call = m.calls[0]
    d = call["forecast_dates"][0]
    assert d == TODAY - timedelta(days=lc.END_LAG_DAYS + lc.WINDOW_DAYS - 1)
    # Seven actual days before d, oldest first, in MW.
    expected = [act[(d - timedelta(days=k)).isoformat()] * 1000 for k in range(7, 0, -1)]
    assert call["recent_actual_loads_mw"] == pytest.approx(expected)
    assert call["forecast_hi_c"] == {"A": [9.0], "B": [9.0]}
    assert call["forecast_temps_c"] == {"A": [5.0], "B": [5.0]}
    assert call["forecast_wind_kph"] == {"A": [15.0], "B": [15.0]}
    assert len(call["recent_avg_temps_f"]) == 7


def test_clamped_on_bad_data():
    info = lc.compute_factor(StubModel(50_000), weather(), actuals(70.0), LOCS, wavg, TODAY)
    assert info["factor"] == lc.FACTOR_MAX
    assert info["clamped"]
    assert info["raw_factor"] == pytest.approx(1.4)


def test_too_few_days_gives_one():
    # Only 12 days of actuals: few window days have a 7-day load lag.
    info = lc.compute_factor(StubModel(), weather(), actuals(51.0, days_back=12), LOCS, wavg, TODAY)
    assert info["days"] < lc.MIN_DAYS
    assert info["factor"] == 1.0


def test_days_missing_weather_or_lags_are_skipped():
    act = actuals(51.0)
    gap = TODAY - timedelta(days=10)
    del act[gap.isoformat()]                     # the day itself
    w = weather()
    no_wx = TODAY - timedelta(days=20)
    for loc in LOCS:
        del w[loc["label"]][no_wx]               # no weather
    info = lc.compute_factor(StubModel(), w, act, LOCS, wavg, TODAY)
    # The gap day is skipped, and so are the days whose 1- or 7-day lag is it.
    assert info["days"] == lc.WINDOW_DAYS - 4


def test_apply_factor_scales_all_bounds():
    fc = [LoadForecast(TODAY, 1, 100.0, 90.0, 110.0, 0, 0, 50.0)]
    lc.apply_factor(fc, 1.05)
    assert (fc[0].mean_load_mw, fc[0].low_load_mw, fc[0].high_load_mw) == pytest.approx((105, 94.5, 115.5))


def test_trim_actuals_keeps_dashboard_window():
    comp = {"actual": actuals(1.0, days_back=40), "da_fcst": {"2026-12-18": 2.0}}
    out = lc.trim_actuals(comp, TODAY)
    assert min(out["actual"]) == (TODAY - timedelta(days=14)).isoformat()
    assert out["da_fcst"] == comp["da_fcst"]
    assert len(comp["actual"]) == 40            # input untouched


def test_enabled_isos():
    assert lc.ENABLED_ISOS == {"pjm", "ercot", "miso", "nyiso", "spp"}


# ---------------------------------------------------------------------------
# Real model classes: load grows 5% after the training period
# ---------------------------------------------------------------------------

def _synthetic(n_days=500, growth_after=None):
    random.seed(1)
    start = TODAY - timedelta(days=n_days)
    load, temps = {}, {}
    for k in range(n_days):
        d = start + timedelta(days=k)
        t = 55 + 20 * math.sin(2 * math.pi * (d.timetuple().tm_yday - 110) / 365) + random.gauss(0, 3)
        h, c = compute_hdd_cdd(t)
        L = 80_000 + 900 * h + 1200 * c - (6000 if d.weekday() >= 5 else 0) + random.gauss(0, 800)
        if growth_after and d >= growth_after:
            L *= 1.05
        load[d], temps[d] = L, t
    return load, temps


def _obs(load, temps, until):
    out = []
    for d in sorted(load):
        if d >= until:
            break
        t = temps[d]
        h, c = compute_hdd_cdd(t)
        lags = [load.get(d - timedelta(days=k)) for k in range(1, 8)]
        lags_ok = [v for v in lags if v is not None]
        out.append(LoadObservation(
            date=d, hdd=h, cdd=c, avg_temp_f=t, hi_temp_f=t + 14.4, lo_temp_f=t - 14.4,
            actual_load_mw=load[d], is_weekend=d.weekday() >= 5, day_of_week=d.weekday(),
            is_holiday=False, day_of_year=d.timetuple().tm_yday,
            temp_lag1_f=temps.get(d - timedelta(days=1)), temp_lag2_f=temps.get(d - timedelta(days=2)),
            temp_lag7_f=temps.get(d - timedelta(days=7)), rolling7_avg_f=t,
            apparent_hi_f=t + 12, dewpoint_hi_f=t - 10, wind_speed_mph=9.3,
            load_lag1_mw=lags[0], load_lag7_mw=lags[6],
            rolling7_load_mw=sum(lags_ok) / len(lags_ok) if lags_ok else None,
        ))
    return out


@pytest.mark.parametrize("module,cls_name,wavg_name", [
    ("pjm_load", "LoadCorrectionModel", "weighted_avg_temp_f"),
    ("ercot_load", "ERCOTLoadModel", "weighted_avg_temp_f_ercot"),
    ("miso_load", "MISOLoadModel", "weighted_avg_temp_f_miso"),
])
def test_real_model_sees_load_growth(module, cls_name, wavg_name):
    pytest.importorskip("xgboost")
    import importlib
    mod = importlib.import_module("temperature_modeling." + module)
    growth_start = TODAY - timedelta(days=70)
    load, temps = _synthetic(growth_after=growth_start)
    model = getattr(mod, cls_name)()
    model.fit(_obs(load, temps, until=growth_start))

    locs = {"pjm_load": "PJM_LOAD_LOCATIONS", "ercot_load": "ERCOT_LOAD_LOCATIONS",
            "miso_load": "MISO_LOAD_LOCATIONS"}[module]
    locations = getattr(mod, locs, None)
    if locations is None:
        src = {"pjm_load": "pjm", "ercot_load": "ercot", "miso_load": "miso"}[module]
        locations = getattr(importlib.import_module("temperature_modeling." + src), locs)
    past = {}
    for loc in locations:
        past[loc["label"]] = {}
        for d, t in temps.items():
            c = (t - 32) * 5 / 9
            past[loc["label"]][d] = {"hi_c": c + 8, "lo_c": c - 8, "apparent_hi_c": c + 6.7,
                                     "dewpoint_c": c - 5.6, "wind_kph": 15.0}
    act = {d.isoformat(): v / 1000 for d, v in load.items()}
    info = lc.compute_factor(model, past, act, locations, getattr(mod, wavg_name), TODAY)
    assert info["days"] >= lc.MIN_DAYS
    # Load lags carry part of the growth, so the gap the factor sees is
    # smaller than 5%, but it should be clearly above 1.
    assert 1.005 < info["raw_factor"] < 1.08


# ---------------------------------------------------------------------------
# precache_forecasts._fetch_one with past days
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


class _Session:
    def __init__(self, n_past, n_fc):
        self.params = None
        self.n_past, self.n_fc = n_past, n_fc

    def get(self, url, params=None, timeout=None):
        self.params = params
        n = self.n_past + self.n_fc
        days = [(TODAY - timedelta(days=self.n_past) + timedelta(days=i)).isoformat() for i in range(n)]
        return _Resp({"daily": {
            "time": days,
            "temperature_2m_max": [50.0 + i for i in range(n)],
            "temperature_2m_min": [30.0 + i for i in range(n)],
            "apparent_temperature_max": [48.0 + i for i in range(n)],
            "dew_point_2m_max": [25.0 + i for i in range(n)],
            "wind_speed_10m_max": [10.0 + i for i in range(n)],
        }})


def test_fetch_one_without_past_days_is_unchanged():
    import precache_forecasts as pf
    s = _Session(0, 15)
    res = pf._fetch_one("A", 0, 0, s)
    assert "past_days" not in s.params
    assert "past" not in res
    assert res["dates"][0] == TODAY.isoformat() and len(res["dates"]) == 15
    assert res["hi"][0] == 50.0


def test_fetch_one_splits_past_days():
    import precache_forecasts as pf
    s = _Session(40, 15)
    res = pf._fetch_one("A", 0, 0, s, past_days=40)
    assert s.params["past_days"] == 40
    assert res["dates"][0] == TODAY.isoformat() and len(res["dates"]) == 15
    assert res["hi"][0] == 90.0 and len(res["hi"]) == 15
    assert len(res["past"]["dates"]) == 40
    pw = pf._past_weather(res["past"])
    d = TODAY - timedelta(days=1)
    assert pw[d]["hi_c"] == pytest.approx((89.0 - 32) * 5 / 9)
    assert pw[d]["wind_kph"] == 49.0
