"""
Tests for the weather-model blend in the live forecast and its backtest.

Run with:  pytest tests/test_weather_blend.py -v
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from temperature_modeling import weather_blend as wb
import backtest_weather_blend as bt

DATES = ["2026-12-20", "2026-12-21", "2026-12-22"]


def base(hi=(40.0, 42.0, 44.0), lo=(30.0, 31.0, 32.0)):
    return {"label": "A", "dates": list(DATES), "hi": list(hi), "lo": list(lo),
            "apparent_hi": [35.0, 36.0, 37.0], "dewpoint_hi": [20.0, 21.0, 22.0],
            "wind_kph": [10.0, 11.0, 12.0], "past": {"dates": ["2026-12-19"], "hi": [1.0]}}


def daily(models, n=3, hi=None):
    d = {"time": list(DATES[:n])}
    for i, m in enumerate(models):
        d["temperature_2m_max_" + m] = hi[i] if hi else [50.0] * n
        d["temperature_2m_min_" + m] = [34.0] * n
        d["apparent_temperature_max_" + m] = [None] * n
        d["dew_point_2m_max_" + m] = [24.0] * n
        d["wind_speed_10m_max_" + m] = [14.0] * n
    return d


def test_parse_splits_models_and_drops_empty():
    d = daily(["ecmwf_ifs025", "ecmwf_aifs025_single"])
    d["temperature_2m_max_empty_model"] = [None, None, None]
    out = wb.parse_multi_model(d, ["ecmwf_ifs025", "ecmwf_aifs025_single", "empty_model"])
    assert set(out["models"]) == {"ecmwf_ifs025", "ecmwf_aifs025_single"}
    assert out["models"]["ecmwf_ifs025"]["hi"] == [50.0, 50.0, 50.0]


def test_parse_single_model_without_suffix():
    d = {"time": DATES, "temperature_2m_max": [1.0, 2.0, 3.0]}
    out = wb.parse_multi_model(d, ["ecmwf_ifs025"])
    assert out["models"]["ecmwf_ifs025"]["hi"] == [1.0, 2.0, 3.0]


def test_blend_averages_with_base_and_skips_missing_values(monkeypatch):
    monkeypatch.setattr(wb, "BLEND_WEIGHTS", {})
    extra = wb.parse_multi_model(daily(["m1", "m2"], hi=[[50.0, 50.0, 50.0], [60.0, None, 60.0]]),
                                 ["m1", "m2"])
    out = wb.blend_location(base(), extra)
    assert out["hi"] == pytest.approx([50.0, 46.0, 51.333333])   # (40+50+60)/3, (42+50)/2, ...
    assert out["lo"] == pytest.approx([(30 + 34 + 34) / 3, (31 + 68) / 3, (32 + 68) / 3])
    # apparent temperature is None in every extra model: base value kept
    assert out["apparent_hi"] == [35.0, 36.0, 37.0]
    assert out["blend_models"] == [3, 2, 3]
    # untouched fields pass through, the input is not modified
    assert out["past"] == base()["past"]
    assert base()["hi"] == [40.0, 42.0, 44.0]


def test_blend_drops_model_past_its_horizon(monkeypatch):
    monkeypatch.setattr(wb, "BLEND_WEIGHTS", {})
    extra = wb.parse_multi_model(daily(["short"], n=2), ["short"])
    out = wb.blend_location(base(), extra)
    assert out["hi"] == pytest.approx([45.0, 46.0, 44.0])
    assert out["blend_models"] == [2, 2, 1]


def test_blend_weights():
    extra = wb.parse_multi_model(daily(["m1"]), ["m1"])
    out = wb.blend_location(base(), extra, weights={"best_match": 3.0, "m1": 1.0})
    assert out["hi"][0] == pytest.approx((40 * 3 + 50) / 4)


def test_failed_fetch_keeps_base_forecast():
    out = wb.blend_location(base(), None)
    assert out["hi"] == base()["hi"] and out["lo"] == base()["lo"]
    assert out["blend_models"] == [1, 1, 1]


def test_env_switches(monkeypatch):
    monkeypatch.setenv("WEATHER_BLEND", "0")
    assert not wb.enabled()
    monkeypatch.setenv("WEATHER_BLEND", "1")
    monkeypatch.setenv("WEATHER_BLEND_MODELS", "a, b,")
    assert wb.models() == ("a", "b")
    monkeypatch.delenv("WEATHER_BLEND_MODELS")
    assert wb.models() == tuple(wb.BLEND_MODELS)


def test_summarise_counts():
    s = wb.summarise({"A": [3, 3, 2], "B": [1, 1, 1]}, ["m1", "m2"])
    assert s["models"] == ["best_match", "m1", "m2"]
    assert s["locations_blended"] == 1
    assert s["models_per_day"] == [2.0, 2.0, 1.5]


# ---- backtest helpers ------------------------------------------------------

def test_backtest_blend_stat_and_weights():
    d = date(2026, 1, 1)
    per_model = {"a": {1: {d: (10.0, 12.0, 8.0)}}, "b": {1: {d: (14.0, 16.0, 12.0)}},
                 "c": {1: {}}}
    assert bt.blend_stat(per_model, {"a": 1, "b": 1, "c": 1}, 1, d) == pytest.approx((12, 14, 10))
    assert bt.blend_stat(per_model, {"c": 1}, 1, d) is None
    errs = [{"a": {1: [(d, 1.0), (d, -1.0)]}, "b": {1: [(d, 2.0), (d, -2.0)]}}]
    w = bt.fit_weights(errs, ["a", "b"])
    assert w["a"] == pytest.approx(4 * w["b"], rel=0.01)
    assert w["a"] + w["b"] == pytest.approx(2.0, rel=0.01)


def test_backtest_weight_counting():
    assert bt.Client.weight(7, 14) == 1.0
    assert bt.Client.weight(7, 28) == 2.0
    assert bt.Client.weight(20, 7) == 2.0


def test_backtest_replay_uses_each_arms_weather():
    """A toy load model (load = 1000 x mean temp) shows each arm gets its own
    blended temperatures at each lead, and that issues need full lag history."""
    from temperature_modeling.models import LoadForecast

    locs = [{"label": "A", "weight": 1.0, "lat": 0, "lon": 0}]

    class Toy:
        def predict_with_uncertainty(self, forecast_temps_c, forecast_dates, **kw):
            return [LoadForecast(valid_date=d, lead_days=i + 1, mean_load_mw=forecast_temps_c["A"][i] * 1000,
                                 low_load_mw=0, high_load_mw=0, avg_temp_f=None, hdd=0, cdd=0)
                    for i, d in enumerate(forecast_dates)]

    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(30)]
    wx = {"A": {"best_match": {k: {d: (10.0, 11.0, 9.0) for d in days} for k in range(1, 8)},
                "m1": {k: {d: (20.0, 21.0, 19.0) for d in days} for k in range(1, 8)}}}
    era5 = {"A": {d: (15.0, 16.0, 14.0) for d in days}}
    actual = {d: 15000.0 for d in days}
    prep = dict(cfg=dict(locations=locs, wavg=lambda m: m["A"] * 9 / 5 + 32, model=Toy()),
                actual=actual, test=days[10:20], wx=wx, era5=era5)
    out = bt.replay(prep, {"best_match": {"best_match": 1}, "blend": {"best_match": 1, "m1": 1}},
                    days[10:20])
    m_base = bt.metrics(out["best_match"][1])
    m_blend = bt.metrics(out["blend"][1])
    assert m_base["mape"] == pytest.approx(100 * 5 / 15, rel=1e-3)
    assert m_blend["mape"] == pytest.approx(0.0, abs=1e-9)
    assert m_base["n"] == 10


def test_default_weights_cover_every_default_model():
    for m in ("best_match",) + tuple(wb.BLEND_MODELS):
        assert wb.BLEND_WEIGHTS.get(m, 0) > 0
