import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

import ercot_dayahead_model as m
import ercot_hourly_model as base


def _frame(days=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-06-01", periods=24 * days, freq="h", tz="UTC")
    load = pd.Series(40000 + rng.normal(0, 500, len(idx)), index=idx)
    df = pd.DataFrame({"load_mw": load, "wind_mw": 0.0, "solar_mw": 0.0, "net_load_mw": load})
    temp = pd.Series(80.0, index=idx)
    return df, temp


def test_issue_time_is_10am_central_the_day_before():
    times = m.issue_times([date(2025, 7, 2), date(2025, 1, 2)])
    issue, last_obs = times[date(2025, 7, 2)]
    assert issue == pd.Timestamp("2025-07-01T15:00", tz="UTC")    # CDT, UTC-5
    assert last_obs == pd.Timestamp("2025-07-01T13:00", tz="UTC")
    assert times[date(2025, 1, 2)][0] == pd.Timestamp("2025-01-01T16:00", tz="UTC")  # CST


def test_issue_features_never_see_load_after_last_observed_hour():
    df, temp = _frame()
    feat = m.add_issue_features(base.build_features(df, temp))
    d = date(2025, 6, 20)
    _, last_obs = m.issue_times([d])[d]
    # Change every load value after the last observed hour; features must not move.
    df2 = df.copy()
    df2.loc[df2.index > last_obs, "load_mw"] = 1e9
    feat2 = m.add_issue_features(base.build_features(df2, temp))
    rows = feat["local_date"] == d
    for col in m.ISSUE_FEATURES:
        a, b = feat.loc[rows, col].to_numpy(), feat2.loc[rows, col].to_numpy()
        assert np.allclose(a, b, equal_nan=True), col
    assert feat.loc[rows, "load_at_issue"].iloc[0] == pytest.approx(df.loc[last_obs, "load_mw"])


def test_latest_same_hour_uses_24h_only_when_known():
    df, temp = _frame()
    feat = m.add_issue_features(base.build_features(df, temp))
    d = date(2025, 6, 20)
    _, last_obs = m.issue_times([d])[d]
    day = feat[feat["local_date"] == d]
    for ts, row in day.iterrows():
        back24 = ts - pd.Timedelta(hours=24)
        expect_ts = back24 if back24 <= last_obs else ts - pd.Timedelta(hours=48)
        assert row["load_latest_same_hour"] == pytest.approx(df.loc[expect_ts, "load_mw"])
    assert day["hours_ahead"].min() > 0


def test_parse_previous_runs():
    payload = {"hourly": {"time": ["2025-01-01T00:00", "2025-01-01T01:00"],
                          "temperature_2m_previous_day1": [1.0, None],
                          "temperature_2m_previous_day2": [2.0, 3.0]}}
    out = m.parse_previous_runs(payload)
    assert set(out) == {"day1", "day2"}
    assert np.isnan(out["day1"].iloc[1])
    assert out["day2"].index[0] == pd.Timestamp("2025-01-01T00:00", tz="UTC")


def test_ercot_official_series_keeps_df_only():
    rows = [{"period": "2025-01-01T05", "type": "DF", "value": "100"},
            {"period": "2025-01-01T05", "type": "D", "value": "90"},
            {"period": "2025-01-01T06", "type": "DF", "value": None}]
    s = m.ercot_official_series(rows)
    assert list(s.values) == [100.0]
    assert s.index[0] == pd.Timestamp("2025-01-01T05:00", tz="UTC")


def test_fetch_gfs_uses_cache_and_model(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "_GFS_CACHE", tmp_path)
    monkeypatch.setattr(base, "_locations", lambda: [{"label": "A B", "lat": 1, "lon": 2, "weight": 1}])
    calls = []

    class Resp:
        status_code = 200

        def json(self):
            return {"hourly": {"time": ["2025-01-01T00:00"],
                               "temperature_2m_previous_day1": [1.0],
                               "temperature_2m_previous_day2": [2.0]}}

    class Sess:
        def get(self, url, params, timeout):
            calls.append(params)
            return Resp()

    out = m.fetch_gfs_temps(date(2025, 1, 1), date(2025, 1, 2), Sess())
    assert calls[0]["models"] == m.GFS_MODEL
    assert out["day2"]["A B"].iloc[0] == 2.0
    m.fetch_gfs_temps(date(2025, 1, 1), date(2025, 1, 2), Sess())
    assert len(calls) == 1  # second call read the cache


def _synthetic(days=120, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-04-01", periods=24 * days, freq="h", tz="UTC")
    local_h = idx.tz_convert("America/Chicago").hour.to_numpy()
    doy = idx.dayofyear.to_numpy()
    temp_f = 75 + 12 * np.sin(2 * math.pi * (local_h - 9) / 24) + 8 * np.sin(2 * math.pi * doy / 365)
    load = 40000 + 600 * np.clip(temp_f - 65, 0, None) + rng.normal(0, 300, len(idx))
    df = pd.DataFrame({"load_mw": load, "wind_mw": 0.0, "solar_mw": 0.0, "net_load_mw": load}, index=idx)
    temp_c = pd.Series((temp_f - 32) * 5 / 9, index=idx)
    return df, temp_c


def test_run_end_to_end_scores_every_variant_on_the_same_hours(monkeypatch):
    pytest.importorskip("xgboost")
    df, temp_c = _synthetic()
    monkeypatch.setattr(base, "_locations", lambda: [{"label": "X", "lat": 0, "lon": 0, "weight": 1.0}])
    noise = np.random.default_rng(2).normal(0, 1.0, len(temp_c))
    gfs = {"day1": {"X": temp_c + noise * 0.5}, "day2": {"X": temp_c + noise}}
    official = (df["load_mw"] * 1.01).rename("pred_ercot")
    _, res = m.run(df, {"X": temp_c}, gfs, official, test_days=20)
    names = [v["name"] for v in res["variants"]]
    assert names[0].startswith("New model, GFS day 2")
    assert "ERCOT's own day-ahead" in names
    n = {v["hourly"]["n_hours"] for v in res["variants"]}
    assert len(n) == 1 and n.pop() == res["test"]["scored_hours"]
    first_test = date.fromisoformat(res["test"]["first_day"])
    for lead in ("day1", "day2"):
        last_train = pd.Timestamp(res["train"][lead]["last"]).tz_convert("America/Chicago").date()
        assert last_train < first_test
    last_old = pd.Timestamp(res["train_merged_model"]["last"]).tz_convert("America/Chicago").date()
    assert last_old < first_test
    md = m.markdown(res)
    assert "| New model, GFS day 2 (honest) |" in md
    json.dumps(res)
