from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import hourly_recency_model as hr


def _wx(hours=24 * 10, start="2025-07-01", temp=None):
    idx = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    t = np.linspace(60, 90, hours) if temp is None else temp
    return pd.DataFrame({"temp_f": t, "dew_f": 55.0, "wind": 10.0, "cloud": 40.0}, index=idx)


def test_top_locations_renormalises():
    locs = [{"label": "a", "weight": 0.5}, {"label": "b", "weight": 0.3},
            {"label": "c", "weight": 0.2}]
    out = hr.top_locations(locs, 2)
    assert [l["label"] for l in out] == ["a", "b"]
    assert sum(l["weight"] for l in out) == pytest.approx(1.0)
    assert out[0]["weight"] == pytest.approx(0.625)


def test_weight_calls_counts_variables_and_days():
    assert hr.weight_calls(4, 7) == 1.0
    assert hr.weight_calls(16, 28) == pytest.approx(3.2)


def test_parse_hourly_and_weighted_series_skip_missing_city():
    payload = {"hourly": {"time": ["2025-01-01T00:00", "2025-01-01T01:00"],
                          "temperature_2m_previous_day1": [10.0, None]}}
    a = hr.parse_hourly(payload, ["temperature_2m_previous_day1"])
    b = a.copy()
    b["temperature_2m_previous_day1"] = [20.0, 30.0]
    locs = [{"label": "a", "weight": 0.75}, {"label": "b", "weight": 0.25}]
    s = hr.weighted_series({"a": a, "b": b}, locs, "temperature_2m_previous_day1")
    assert s.iloc[0] == pytest.approx(12.5)
    assert s.iloc[1] == pytest.approx(30.0)   # city a missing that hour


def test_grid_weather_units_and_lead_choice():
    idx = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")
    f = pd.DataFrame({hr.column("temperature_2m", 2): [0.0, 10.0, 20.0],
                      hr.column("dew_point_2m", 3): [0.0, 0.0, 0.0],
                      hr.column("wind_speed_10m", 3): [5.0, 5.0, 5.0],
                      hr.column("cloud_cover", 3): [50.0, 50.0, 50.0]}, index=idx)
    out = hr.grid_weather({"x": f}, [{"label": "x", "weight": 1.0}], 2, 3)
    assert out["temp_f"].tolist() == pytest.approx([32.0, 50.0, 68.0])
    assert out["dew_f"].iloc[0] == pytest.approx(32.0)
    assert out["wind"].iloc[0] == 5.0


def test_build_features_never_look_ahead():
    wx = _wx()
    a = hr.build_features(wx, "America/New_York")
    wx2 = wx.copy()
    cut = wx.index[150]
    wx2.loc[wx2.index > cut, "temp_f"] += 40.0
    b = hr.build_features(wx2, "America/New_York")
    cols = [c for c in hr.RECENCY_FEATURES if c in a]
    pd.testing.assert_frame_equal(a.loc[:cut, cols], b.loc[:cut, cols])


def test_build_features_lags_and_day_means():
    wx = _wx(hours=24 * 5, temp=np.arange(24 * 5, dtype=float))
    f = hr.build_features(wx, "UTC")
    t = f.index[100]
    assert f.loc[t, "temp_lag1"] == 99.0
    assert f.loc[t, "temp_lag24"] == 76.0
    assert f.loc[t, "temp_day1"] == pytest.approx(np.mean(np.arange(76, 100)))
    assert f.loc[t, "temp_day2"] == pytest.approx(np.mean(np.arange(52, 76)))
    assert set(hr.RECENCY_FEATURES) <= set(f.columns)
    assert set(hr.BASE_FEATURES) < set(hr.RECENCY_FEATURES)


def test_daily_means_need_most_hours():
    wx = _wx(hours=48, start="2025-07-01")
    load = pd.Series(100.0, index=wx.index)
    f = hr.build_features(wx, "UTC", load)
    f["p"] = 110.0
    f.loc[f.index[30:36], "p"] = np.nan     # day 2 keeps 18 hours
    p, a = hr.daily_means(f, "p")
    assert list(p.index) == [date(2025, 7, 1)]
    assert p.iloc[0] == 110.0 and a.iloc[0] == 100.0


def test_daily_stats_local_uses_local_days():
    idx = pd.date_range("2025-07-01T04:00", periods=48, freq="h", tz="UTC")
    s = pd.Series(np.r_[np.full(24, 10.0), np.full(24, 20.0)], index=idx)
    st = hr.daily_stats_local(s, "America/New_York")
    assert st[date(2025, 7, 1)] == (10.0, 10.0, 10.0)
    assert st[date(2025, 7, 2)] == (20.0, 20.0, 20.0)


def test_level_factor_window_min_days_and_cap():
    issue = date(2025, 8, 1)
    days = [issue - timedelta(days=k) for k in range(2, 30)]
    pred = {d: 100.0 for d in days}
    act = {d: 103.0 for d in days}
    assert hr.level_factor(pred, act, issue) == pytest.approx(1.03)
    # The day before issue is not known yet: it must not count.
    pred[issue - timedelta(days=1)] = 1.0
    act[issue - timedelta(days=1)] = 1000.0
    assert hr.level_factor(pred, act, issue) == pytest.approx(1.03)
    few = {d: 100.0 for d in days[:6]}
    assert hr.level_factor(few, act, issue) == 1.0
    big = {d: 150.0 for d in days}
    assert hr.level_factor(pred, big, issue) == hr.LC_MAX


def test_apply_level_uses_issue_date_of_each_lead():
    d0 = date(2025, 8, 1)
    lead1 = {d0 - timedelta(days=k): 100.0 for k in range(0, 60)}
    act = {d: 110.0 for d in lead1}
    preds = {1: lead1, 3: {d0: 100.0}}
    out = hr.apply_level(preds, act, 3, True)
    assert out[d0] == pytest.approx(110.0)
    assert hr.apply_level(preds, act, 3, False)[d0] == 100.0


def test_metrics_and_first_full_year():
    m = hr.metrics({1: 110.0, 2: 90.0, 3: None}, {1: 100.0, 2: 100.0})
    assert m == {"n": 2, "mape": 10.0, "mae": 10.0, "bias": 0.0}
    pr = {2024: {"temperature_2m": 1.0, "dew_point_2m": 0.0, "wind_speed_10m": 1.0,
                 "cloud_cover": 1.0},
          2025: {v: 1.0 for v in hr.VARS}}
    assert hr.first_full_year(pr) == 2025


def test_windows_leave_warmup_between_train_and_score():
    tr, te, sc = hr.windows(date(2026, 12, 17), 365, 2.75, 2022)
    assert sc == date(2025, 12, 18)
    assert te == sc - timedelta(days=hr.WARMUP_DAYS)
    assert tr >= date(2022, 1, 1) and tr < te


def test_score_grid_compares_on_common_days():
    idx = pd.date_range("2025-06-01", "2025-09-30 23:00", freq="h", tz="UTC")
    wx = _wx(hours=len(idx), start="2025-06-01")
    load = pd.Series(1000.0, index=idx)
    hourly = {}
    for lead in hr.TEMP_LEADS:
        f = hr.build_features(wx, "UTC", load)
        f["hourly_base"] = 1100.0
        f["hourly_recency"] = 1000.0 + 10.0 * lead
        hourly[lead] = f
    days = sorted(set(hourly[1]["local_date"]))
    cur = {lead: {d: 1050.0 for d in days} for lead in hr.TEMP_LEADS}
    actual_c = {d: 1000.0 for d in days if d != days[-1]}   # one day missing
    official = pd.Series(1020.0, index=idx)
    g = hr.score_grid("caiso", hourly, (cur, actual_c, {}), official, days[40], days[-1])
    assert g["daily_mape"]["hourly_recency"]["1"]["mape"] == pytest.approx(1.0)
    assert g["daily_mape"]["hourly_base"]["1"]["mape"] == pytest.approx(10.0)
    assert g["daily_mape"]["daily_current"]["1"]["mape"] == pytest.approx(5.0)
    n = {a: g["daily_mape"][a]["1"]["n"] for a in ("hourly_base", "hourly_recency", "daily_current")}
    assert len(set(n.values())) == 1
    # A constant 1% overshoot is fully removed by the level factor.
    assert g["daily_mape"]["hourly_recency_lc"]["1"]["mape"] == pytest.approx(0.0, abs=1e-9)
    assert g["hourly"]["hourly_recency"]["1"]["hourly_mape"] == pytest.approx(1.0)
    assert g["iso_official"]["hourly_mape"] == pytest.approx(2.0)
    assert g["days_available"]["daily_current"]["1"] < g["days_available"]["hourly_recency"]["1"]


def test_observed_weather_is_renamed_to_day1_columns():
    calls = []

    class FakeClient:
        def get(self, params, key, n_vars, n_days, url=None):
            calls.append((url, params.get("models")))
            return {"hourly": {"time": ["2024-01-01T00:00"], "temperature_2m": [5.0],
                               "dew_point_2m": [1.0], "wind_speed_10m": [3.0],
                               "cloud_cover": [80.0]}}

    loc = {"label": "X", "lat": 1.0, "lon": 2.0, "weight": 1.0}
    f = hr.fetch_location(FakeClient(), "pjm", loc, date(2024, 1, 1), date(2024, 1, 2),
                          list(hr.VARS), "era5", observed=True)
    assert list(f.columns) == [hr.column(v, 1) for v in hr.VARS]
    assert calls[0] == (hr.ARCHIVE_URL, None)


def test_quarters_cover_range_without_gaps():
    qs = list(hr._quarters(date(2025, 2, 10), date(2025, 7, 3)))
    assert qs == [(date(2025, 2, 10), date(2025, 3, 31)), (date(2025, 4, 1), date(2025, 6, 30)),
                  (date(2025, 7, 1), date(2025, 7, 3))]


def test_saved_hourly_reads_operator_months(tmp_path, monkeypatch):
    monkeypatch.setattr(hr, "OPERATOR_DIR", tmp_path)
    (tmp_path / "caiso_2025-01.csv").write_text("utc_hour,load_mw\n2025-01-01T06,21000.5\n")
    (tmp_path / "caiso_2025-02.csv").write_text("utc_hour,load_mw\n2025-02-01T06,22000\n")
    (tmp_path / "isone_2025-01.csv").write_text("utc_hour,load_mw\n2025-01-01T06,1\n")
    rows = hr.saved_hourly("caiso")
    assert [(r["period"], r["value"], r["type"], r["respondent"]) for r in rows] == [
        ("2025-01-01T06", 21000.5, "D", "CISO"), ("2025-02-01T06", 22000.0, "D", "CISO")]
    assert hr.saved_hourly("pjm") == []


def test_operator_rows_are_hour_ending():
    import collect_operator_hourly as coh
    s = pd.Series([100.0, 200.0], index=pd.date_range("2025-01-01T05", periods=2, freq="h", tz="UTC"))
    assert coh.to_rows(s)["utc_hour"].tolist() == ["2025-01-01T06", "2025-01-01T07"]
    assert list(coh.months(date(2025, 1, 20), date(2025, 3, 2))) == [
        (date(2025, 1, 20), date(2025, 1, 31), "2025-01"),
        (date(2025, 2, 1), date(2025, 2, 28), "2025-02"),
        (date(2025, 3, 1), date(2025, 3, 2), "2025-03")]


def test_extend_actuals_scales_only_from_before_the_window():
    own = {date(2025, 1, 1) + timedelta(days=k): 110.0 for k in range(40)}
    other = {date(2025, 1, 1) + timedelta(days=k): 100.0 for k in range(80)}
    other[date(2025, 3, 1)] = 50.0
    cut = date(2025, 2, 10)
    merged, ratio, n = hr.extend_actuals(own, other, cut)
    assert ratio == pytest.approx(1.1) and n == 40
    assert merged[date(2025, 3, 1)] == pytest.approx(55.0)
    assert merged[date(2025, 1, 5)] == 110.0
    assert hr.extend_actuals({date(2025, 1, 1): 1.0}, other, cut)[1] is None


def test_daily_truth_and_peak_hours():
    idx = pd.date_range("2025-07-01", periods=24 * 3, freq="h", tz="UTC")
    load = pd.Series(np.where(idx.hour == 22, 200.0, 100.0), index=idx)
    t = hr.daily_truth(load, "America/New_York")
    assert date(2025, 7, 1) in t and t[date(2025, 7, 1)] == pytest.approx(100.0 + 100.0 / 24)
    assert hr.peak_hours(load, "America/New_York") == {"jul": 18}
