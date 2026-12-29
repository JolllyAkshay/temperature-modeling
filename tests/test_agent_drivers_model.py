"""
Drivers from a real (small) XGBoost load model: the saved features give the
same prediction, the drivers add up to it, and recording them leaves the
forecast exactly as it was.
"""

import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("xgboost")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from temperature_modeling.agent import drivers  # noqa: E402
from temperature_modeling.models import LoadObservation  # noqa: E402
from temperature_modeling.pjm_load import LoadCorrectionModel, compute_hdd_cdd  # noqa: E402

LOCS = [{"label": "A", "weight": 1.0, "lat": 0, "lon": 0}]


def wavg(c_map):
    return sum(v * 9 / 5 + 32 for v in c_map.values()) / len(c_map)


@pytest.fixture(scope="module")
def model():
    rng = random.Random(1)
    obs, start = [], date(2024, 1, 1)
    loads = {}
    for i in range(500):
        d = start + timedelta(days=i)
        t = 50 + 25 * __import__("math").sin(i / 58) + rng.uniform(-5, 5)
        hdd, cdd = compute_hdd_cdd(t)
        load = 90000 + 900 * hdd + 1200 * cdd - (6000 if d.weekday() >= 5 else 0) + rng.uniform(-800, 800)
        loads[d] = load
        lag = lambda k: loads.get(d - timedelta(days=k))
        obs.append(LoadObservation(date=d, hdd=hdd, cdd=cdd, avg_temp_f=t, hi_temp_f=t + 8, lo_temp_f=t - 8,
                                   actual_load_mw=load, is_weekend=d.weekday() >= 5, day_of_week=d.weekday(),
                                   is_holiday=False, day_of_year=d.timetuple().tm_yday,
                                   load_lag1_mw=lag(1), load_lag7_mw=lag(7)))
    m = LoadCorrectionModel()
    m.fit(obs)
    return m


def _forecast(model):
    days = [date(2026, 1, 5) + timedelta(days=i) for i in range(5)]
    temps = {"A": [-5.0, -2.0, 0.0, 3.0, 6.0]}
    return model.predict_with_uncertainty(
        forecast_temps_c=temps, forecast_hi_c={"A": [t + 4 for t in temps["A"]]},
        forecast_lo_c={"A": [t - 4 for t in temps["A"]]}, gefs_spread_c={},
        forecast_dates=days, recent_avg_temps_f=[30.0] * 7, locations=LOCS, weighted_avg_fn=wavg,
        recent_actual_loads_mw=[120000.0] * 7)


def test_features_reproduce_prediction(model):
    for lf in _forecast(model):
        assert lf.features is not None and len(lf.features) == 34
        assert model.predict([lf.features])[0] == pytest.approx(lf.mean_load_mw)
        assert set(lf.inputs) >= {"avg_f", "hi_f", "lo_f"}


def test_drivers_add_up_to_prediction(model):
    recs = drivers.forecast_days(model, _forecast(model))
    for r in recs:
        assert r["raw_mw"] == pytest.approx(r["mean_raw_mw"], abs=2.0)


def test_forecast_unchanged_by_recording(model):
    a = [(f.mean_load_mw, f.low_load_mw, f.high_load_mw) for f in _forecast(model)]
    fc = _forecast(model)
    drivers.forecast_days(model, fc)
    assert [(f.mean_load_mw, f.low_load_mw, f.high_load_mw) for f in fc] == a


def test_observed_days(model):
    d0 = date(2026, 1, 20)
    weather = {"A": {d0 - timedelta(days=k): {"hi_c": 2.0, "lo_c": -6.0} for k in range(0, 9)}}
    actual = {(d0 - timedelta(days=k)).isoformat(): 118.0 for k in range(0, 9)}
    recs = drivers.observed_days(model, weather, actual, LOCS, wavg, [d0])
    assert len(recs) == 1 and recs[0]["actual_mw"] == 118000.0
    assert recs[0]["raw_mw"] == pytest.approx(recs[0]["predicted_mw"], abs=2.0)
