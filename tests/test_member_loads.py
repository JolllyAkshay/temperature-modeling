"""
Tests for load averaged over weather ensemble members.

Run with:  pytest tests/test_member_loads.py -v
"""

import math
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

pd = pytest.importorskip("pandas")

from temperature_modeling import member_loads as ml
from temperature_modeling.models import LoadForecast

D0 = date(2026, 12, 20)
DATES = [D0 + timedelta(days=k) for k in range(3)]
LOCS = [{"label": "A", "weight": 0.75, "lat": 0, "lon": 0},
        {"label": "B", "weight": 0.25, "lat": 0, "lon": 0}]


def wavg(c_map):
    tw = sum(l["weight"] for l in LOCS if l["label"] in c_map)
    c = sum(l["weight"] * c_map[l["label"]] for l in LOCS if l["label"] in c_map) / tw
    return c * 9 / 5 + 32


def frame(members=(0, 1), offset=None, iso="pjm", days=3, drop=None):
    """Three-hourly rows: temperature = 10 + member offset + 4 * sin(hour)."""
    offset = offset or {0: 0.0, 1: -10.0}
    rows = []
    start = datetime(D0.year, D0.month, D0.day, tzinfo=timezone.utc)
    for m in members:
        for loc in LOCS:
            for h in range(0, 24 * days, 3):
                t = start + timedelta(hours=h)
                if drop and (m, loc["label"], h) in drop:
                    continue
                rows.append({"iso": iso, "location": loc["label"], "weight": loc["weight"],
                             "time": t, "member": m,
                             "temperature_2m": 10 + offset[m] + 4 * math.sin(h / 24 * 2 * math.pi),
                             "dew_point_2m": 2.0, "wind_speed_10m": 5.0})
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["iso"] = df["iso"].astype("category")
    df["location"] = df["location"].astype("category")
    return df


class ConvexModel:
    """Load grows with the square of degrees below 18 °C (avg of the
    weighted temperature), like winter heating load; records its calls."""

    def __init__(self):
        self.calls = []

    def predict_with_uncertainty(self, **kw):
        self.calls.append(kw)
        out = []
        for i, d in enumerate(kw["forecast_dates"]):
            c_map = {k: v[i] for k, v in kw["forecast_temps_c"].items()
                     if i < len(v) and v[i] is not None}
            if not c_map:
                continue
            t_c = (wavg(c_map) - 32) * 5 / 9
            mw = 50_000 + 100 * max(0.0, 18 - t_c) ** 2
            out.append(LoadForecast(d, i, mw, mw * 0.9, mw * 1.1, 0.0, 0.0, wavg(c_map)))
        return out


def test_daily_inputs_are_utc_days_with_all_readings():
    by = ml.daily_member_inputs(frame(), "pjm", DATES)
    assert set(by) == {0, 1}
    hi = by[0]["hi_c"]["A"]
    lo = by[0]["lo_c"]["A"]
    # Readings at 0,3,...,21 h: max of 4 sin is at 6 h (=4), min at 18 h (=-4).
    assert hi == pytest.approx([14.0] * 3)
    assert lo == pytest.approx([6.0] * 3)
    assert by[0]["avg_c"]["A"] == pytest.approx([10.0] * 3)
    assert by[1]["avg_c"]["A"] == pytest.approx([0.0] * 3)
    assert by[0]["wind_kph"]["A"] == pytest.approx([18.0] * 3)  # 5 m/s
    assert by[0]["dewpoint_c"]["A"] == pytest.approx([2.0] * 3)
    assert by[0]["apparent_hi_c"]["A"][0] == pytest.approx(ml.apparent_temp_c(14.0, 2.0, 5.0))


def test_incomplete_day_is_left_out():
    by = ml.daily_member_inputs(frame(drop={(0, "A", 27)}), "pjm", DATES)
    assert by[0]["hi_c"]["A"][1] is None          # day 2 lost a reading
    assert by[0]["hi_c"]["A"][0] is not None
    assert by[0]["hi_c"]["B"][1] is not None


def test_other_iso_and_dates_outside_window_ignored():
    assert ml.daily_member_inputs(frame(iso="miso"), "pjm", DATES) == {}
    by = ml.daily_member_inputs(frame(days=3), "pjm", DATES[:1])
    assert len(by[0]["hi_c"]["A"]) == 1


def test_apparent_temp_formula():
    # BoM: 20 C, dew point 10 C (e = 12.3 hPa), 2 m/s wind.
    e = 6.105 * math.exp(17.27 * 10 / (237.7 + 10))
    assert ml.apparent_temp_c(20, 10, 2) == pytest.approx(20 + 0.33 * e - 1.4 - 4.0)


def test_mean_inputs_average_members():
    by = ml.daily_member_inputs(frame(), "pjm", DATES)
    mean = ml.mean_inputs(by)
    assert mean["avg_c"]["A"] == pytest.approx([5.0] * 3)


def test_member_average_beats_mean_weather_when_load_is_convex():
    by = ml.daily_member_inputs(frame(), "pjm", DATES)
    model = ConvexModel()
    r = ml.ensemble_loads(model, by, DATES, LOCS, wavg, [40.0] * 8, [50_000.0] * 7)
    assert r["members"] == 2 and r["complete"]
    # Members at 10 C and 0 C: loads 50000+100*64 and 50000+100*324.
    assert r["member_avg_mw"][0] == pytest.approx(50_000 + 100 * (64 + 324) / 2)
    assert r["mean_weather_mw"][0] == pytest.approx(50_000 + 100 * 13 ** 2)
    assert r["control_mw"][0] == pytest.approx(50_000 + 100 * 64)
    # Each member run gets the live forecast's seeds.
    assert model.calls[0]["recent_actual_loads_mw"] == [50_000.0] * 7
    assert model.calls[0]["gefs_spread_c"] == {}
    assert len(model.calls) == 3  # two members + mean weather


def test_member_missing_a_city_does_not_count_that_day():
    drop = {(1, "B", h) for h in range(24, 48, 3)}
    by = ml.daily_member_inputs(frame(drop=drop), "pjm", DATES)
    r = ml.ensemble_loads(ConvexModel(), by, DATES, LOCS, wavg)
    assert r["member_mw"][1][1] is None
    assert r["member_avg_mw"][1] == pytest.approx(r["member_mw"][0][1])


def test_deadline_stops_member_loop():
    by = ml.daily_member_inputs(frame(), "pjm", DATES)
    r = ml.ensemble_loads(ConvexModel(), by, DATES, LOCS, wavg, deadline=0.0)
    assert not r["complete"] and r["members"] == 0
    assert r["member_avg_mw"] == [None] * 3


def test_pool_weights_ensembles_equally():
    per = {"a": {"member_avg_mw": [100.0, None], "mean_weather_mw": [90.0, 1.0]},
           "b": {"member_avg_mw": [200.0, 5.0], "mean_weather_mw": [180.0, 4.0]}}
    assert ml.pool(per, "member_avg_mw", 2) == pytest.approx([150.0, 5.0])
    assert ml.pool(per, "mean_weather_mw", 2) == pytest.approx([135.0, 4.0])


def test_member_spread_quantiles():
    per = {"a": {"member_mw": {0: [1.0], 1: [2.0]}}, "b": {"member_mw": {0: [3.0], 1: [5.0]}}}
    assert ml.member_spread(per, 1, 0.0) == [1.0]
    assert ml.member_spread(per, 1, 1.0) == [5.0]
    assert ml.member_spread(per, 1, 0.5) == pytest.approx([2.5])


def test_shadow_forecast_keeps_headline_and_adds_gap(tmp_path, monkeypatch):
    path = tmp_path / "ens_20261220_ecmwf_ifs.parquet"
    frame().to_parquet(path, index=False)
    monkeypatch.setattr(ml, "latest_archive", lambda cache_dir, session: (D0, {"ecmwf_ifs": path}))
    ml._FRAMES.clear()
    headline = {d: 60_000.0 for d in DATES}
    out = ml.shadow_forecast("pjm", ConvexModel(), DATES, headline, LOCS, wavg,
                             tmp_path, session=None, level_factor=1.02, budget_s=60)
    gap = 100 * (64 + 324) / 2 - 100 * 169
    assert out["archive_day"] == "2026-12-20"
    assert out["models"] == {"ecmwf_ifs": 2}
    assert out["adjusted_gw"][0] == pytest.approx(round((60_000 + gap * 1.02) / 1000, 2))
    assert out["member_avg_gw"][0] == pytest.approx(round((50_000 + 100 * 194) * 1.02 / 1000, 2))
    assert out["mean_weather_gw"][0] == pytest.approx(round((50_000 + 100 * 169) * 1.02 / 1000, 2))
    assert out["member_p10_gw"][0] < out["member_p90_gw"][0]


def test_shadow_forecast_none_without_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "latest_archive", lambda cache_dir, session: (None, {}))
    assert ml.shadow_forecast("pjm", ConvexModel(), DATES, {}, LOCS, wavg, tmp_path, None) is None


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("MEMBER_LOAD_AVERAGE", "0")
    assert not ml.enabled()
    monkeypatch.delenv("MEMBER_LOAD_AVERAGE")
    assert ml.enabled()


def test_archive_url():
    assert ml.archive_url(D0, "gfs_ens") == (
        "https://github.com/JolllyAkshay/temperature-modeling/releases/download/"
        "ensemble-archive-2026-12/ens_20261220_gfs_ens.parquet")
