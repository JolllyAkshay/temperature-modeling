"""
Tests for WeatherNext 2 (an ensemble-mean model) in the weather blend.

Run with:  pytest tests/test_weathernext2_blend.py -v
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from temperature_modeling import weather_blend as wb
import backtest_weathernext2 as bw

WN2 = "google_weathernext2_ensemble_mean"
DATES = ["2026-12-20", "2026-12-21", "2026-12-22"]


class Resp:
    def __init__(self, data, status=200):
        self.data, self.status = data, status

    def raise_for_status(self):
        if self.status != 200:
            raise RuntimeError("HTTP %d" % self.status)

    def json(self):
        return self.data


class Session:
    """Answers the forecast and ensemble APIs from canned daily blocks."""

    def __init__(self, forecast=None, ensemble=None):
        self.answers = {wb.FORECAST_URL: forecast, wb.ENSEMBLE_URL: ensemble}
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        a = self.answers[url]
        if a is None:
            return Resp({}, status=503)
        return Resp({"daily": a})


def fc_daily(model, dates=DATES, hi=50.0):
    return {"time": list(dates),
            "temperature_2m_max_" + model: [hi] * len(dates),
            "temperature_2m_min_" + model: [30.0] * len(dates),
            "apparent_temperature_max_" + model: [45.0] * len(dates),
            "dew_point_2m_max_" + model: [20.0] * len(dates),
            "wind_speed_10m_max_" + model: [12.0] * len(dates)}


def ens_daily(dates=DATES, hi=(40.0, 41.0, 42.0)):
    # One model requested, so Open-Meteo may leave the suffix off.
    return {"time": list(dates), "temperature_2m_max": list(hi),
            "temperature_2m_min": [28.0] * len(dates), "wind_speed_10m_max": [20.0] * len(dates)}


def test_ensemble_mean_goes_to_the_ensemble_api_with_its_own_variables():
    s = Session(forecast=fc_daily("ecmwf_ifs025"), ensemble=ens_daily())
    out = wb.fetch_models(40.0, -75.0, s, ["ecmwf_ifs025", WN2])
    urls = [u for u, _ in s.calls]
    assert urls == [wb.FORECAST_URL, wb.ENSEMBLE_URL]
    ens_params = s.calls[1][1]
    assert ens_params["models"] == WN2
    assert "dew_point_2m_max" not in ens_params["daily"]
    assert "apparent_temperature_max" not in ens_params["daily"]
    assert WN2 not in s.calls[0][1]["models"]
    assert out["models"][WN2]["hi"] == [40.0, 41.0, 42.0]
    assert out["models"]["ecmwf_ifs025"]["hi"] == [50.0] * 3


def test_one_failed_request_keeps_the_other_models():
    s = Session(forecast=None, ensemble=ens_daily())
    out = wb.fetch_models(40.0, -75.0, s, ["ecmwf_ifs025", WN2])
    assert list(out["models"]) == [WN2]
    s = Session(forecast=fc_daily("ecmwf_ifs025"), ensemble=None)
    out = wb.fetch_models(40.0, -75.0, s, ["ecmwf_ifs025", WN2])
    assert list(out["models"]) == ["ecmwf_ifs025"]


def test_all_requests_failing_raises():
    s = Session(forecast=None, ensemble=None)
    with pytest.raises(RuntimeError):
        wb.fetch_models(40.0, -75.0, s, ["ecmwf_ifs025", WN2])


def test_merge_aligns_ensemble_dates_to_forecast_dates():
    s = Session(forecast=fc_daily("ecmwf_ifs025"),
                ensemble=ens_daily(dates=DATES[1:], hi=(41.0, 42.0)))
    out = wb.fetch_models(40.0, -75.0, s, ["ecmwf_ifs025", WN2])
    assert out["dates"] == DATES
    assert out["models"][WN2]["hi"] == [None, 41.0, 42.0]


def test_bias_is_removed_before_blending_and_missing_variables_left_to_others(monkeypatch):
    monkeypatch.setattr(wb, "BLEND_WEIGHTS", {})
    base = {"label": "A", "dates": list(DATES), "hi": [40.0] * 3, "lo": [30.0] * 3,
            "apparent_hi": [35.0] * 3, "dewpoint_hi": [20.0] * 3, "wind_kph": [10.0] * 3}
    extra = {"dates": list(DATES), "models": {WN2: {"hi": [36.0] * 3, "lo": [30.0] * 3,
                                                    "wind_kph": [10.0] * 3}}}
    out = wb.blend_location(base, extra, bias_f={WN2: {"hi": -4.0}})
    assert out["hi"] == pytest.approx([40.0] * 3)      # 36 + 4 averaged with 40
    assert out["apparent_hi"] == [35.0] * 3             # WN2 has none: base kept
    assert out["dewpoint_hi"] == [20.0] * 3


def _prep(days, missing=None):
    locs = [{"label": "A", "lat": 0, "lon": 0, "weight": 1.0},
            {"label": "B", "lat": 0, "lon": 0, "weight": 1.0}]
    wx, era5 = {}, {}
    for l in locs:
        per = {k: {} for k in range(1, 8)}
        for d in days:
            for k in range(1, 8):
                if missing and (l["label"], d, k) == missing:
                    continue
                per[k][d] = (11.0, 16.0, 6.0)
        wx[l["label"]] = {WN2: per}
        era5[l["label"]] = {d: (10.0, 17.0, 5.0) for d in days}
    return {"cfg": {"locations": locs}, "wx": wx, "era5": era5, "test": list(days)}


def test_backtest_coverage_bias_and_correction():
    d0 = date(2026, 11, 1)
    days = [d0 + timedelta(days=i) for i in range(20)]
    p = _prep(days, missing=("B", d0 + timedelta(days=5), 3))
    # Issue for d0+3 needs lead 3 on d0+5, which B lacks.
    assert bw.covered(p, WN2, d0)
    assert not bw.covered(p, WN2, d0 + timedelta(days=3))
    bias = bw.fit_bias({"x": p}, WN2, {"x": days})
    assert bias == pytest.approx((1.0, -1.0, 1.0))
    bw.add_corrected(p, WN2, bias, WN2 + "_bc")
    assert p["wx"]["A"][WN2 + "_bc"][1][d0] == pytest.approx((10.0, 17.0, 5.0))
