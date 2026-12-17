import math

import numpy as np
import pandas as pd
import pytest

import ercot_hourly_model as m


def _synthetic(days=120, seed=0):
    """Hourly load that rises with heat and peaks late afternoon, local time."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-05-01", periods=24 * days, freq="h", tz="UTC")
    local_h = idx.tz_convert("America/Chicago").hour.to_numpy()
    doy = idx.dayofyear.to_numpy()
    temp_f = 75 + 12 * np.sin(2 * math.pi * (local_h - 9) / 24) + 8 * np.sin(2 * math.pi * doy / 365)
    load = 40000 + 600 * np.clip(temp_f - 65, 0, None) + rng.normal(0, 300, len(idx))
    df = pd.DataFrame({"load_mw": load, "wind_mw": 10000.0, "solar_mw": 0.0}, index=idx)
    df["net_load_mw"] = df["load_mw"] - df["wind_mw"]
    return df, pd.Series(temp_f, index=idx, name="temp_f")


def test_load_history_parses_and_dedupes(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text(
        "utc_hour,load_mw,wind_mw,solar_mw,net_load_mw\n"
        "2025-01-01T01,2,1,0,1\n"
        "2025-01-01T00,1,1,0,0\n"
        "2025-01-01T01,3,1,0,2\n"
    )
    df = m.load_history(p)
    assert list(df["load_mw"]) == [1.0, 3.0]
    assert str(df.index.tz) == "UTC"


def test_weighted_temp_skips_missing_city():
    idx = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")
    locs = [{"label": "A", "weight": 0.75}, {"label": "B", "weight": 0.25}]
    temps = {"A": pd.Series([0.0, np.nan], index=idx), "B": pd.Series([100.0, 100.0], index=idx)}
    out = m.weighted_temp_f(temps, locs)
    assert out.iloc[0] == pytest.approx(0.75 * 32 + 0.25 * 212)
    assert out.iloc[1] == pytest.approx(212.0)


def test_build_features_uses_local_hour_and_long_lags():
    df, t = _synthetic(days=10)
    f = m.build_features(df, t)
    first = f.index[0].tz_convert("America/Chicago")
    assert f["hour"].iloc[0] == first.hour
    assert pd.isna(f["load_lag_48"].iloc[47])
    assert f["load_lag_48"].iloc[48] == df["load_mw"].iloc[0]
    assert f["load_lag_168"].iloc[168] == df["load_mw"].iloc[0]
    assert "load_lag_24" not in f.columns


def test_evening_ramp_window():
    hours = list(range(24))
    loads = [100.0] * 24
    loads[18], loads[19], loads[20] = 140, 160, 170   # rise 70 over 17->20
    loads[3] = 1000.0                                                  # outside window
    assert m.evening_ramp(loads, hours) == pytest.approx(70.0)
    assert math.isnan(m.evening_ramp([1.0] * 5, list(range(5))))


def test_daily_stats_skips_partial_days():
    df, t = _synthetic(days=4)
    f = m.build_features(df, t)
    stats = m.daily_stats(f, "load_mw")
    for d, g in f.groupby("local_date"):
        if len(g) != 24:
            assert d not in stats.index
    assert len(stats) >= 2


def test_score_perfect_prediction():
    df, t = _synthetic(days=10)
    f = m.build_features(df, t)
    f["pred"] = f["load_mw"]
    s = m.score(f, "pred")
    assert s["hourly"]["mape"] == pytest.approx(0.0)
    assert s["daily"]["peak_hour_within_1h"] == 1.0
    assert s["daily"]["ramp_mae_mw"] == pytest.approx(0.0)


def test_time_split_holds_out_last_days():
    df, t = _synthetic(days=20)
    f = m.build_features(df, t)
    train, test = m.time_split(f, 5)
    assert train.index.max() < test.index.min()
    assert len(set(test["local_date"])) == 5


def test_fit_beats_naive_on_weather_driven_load():
    pytest.importorskip("xgboost")
    df, t = _synthetic(days=120)
    f = m.build_features(df, t)
    _, res = m.fit_and_score(f, test_days=20)
    assert res["model"]["hourly"]["mape"] < res["naive_same_hour_last_week"]["hourly"]["mape"]
    assert res["model"]["daily"]["n_days"] >= 18
