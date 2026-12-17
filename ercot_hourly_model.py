"""
Hourly ERCOT load model with day-ahead peak and evening-ramp scoring.

The production models predict daily mean load. Storage dispatch, scarcity
pricing and flexible loads key off two things a daily mean can't show: the
size and hour of the daily peak, and how fast load climbs into the evening.
This is the first hourly model, trained on the ERCOT hourly history that
collect_ercot_hourly.py writes.

Inputs
  - api_cache/ercot_hourly.csv from collect_ercot_hourly.py
    (utc_hour, load_mw, wind_mw, solar_mw, net_load_mw)
  - hourly 2 m air temperature for the 12 ERCOT_LOAD_LOCATIONS from the free
    Open-Meteo archive (ERA5), population-weighted. Cached under
    api_cache/ercot_hourly_weather/.

Model
  XGBoost on calendar features (local hour, weekday, season, federal
  holidays), weighted temperature and its recent history, and load lags of
  48 h and 168 h. Lags shorter than 48 h are left out on purpose: a forecast
  for tomorrow made this morning cannot see today's evening load.

Scoring (last --test-days days held out, trained on everything before)
  - hourly MAPE
  - daily peak: MAPE of the peak MW, and how often the peak hour is right
    within one hour
  - evening ramp: the largest 3-hour rise in load between 2 PM and 10 PM
    Central, MAE in MW
  each against a seasonal naive baseline (same hour one week earlier).

Weather here is observed, not forecast, so these are best-case numbers for
the model itself; scoring with forecast weather at real lead times is the
next step.

Usage
    python collect_ercot_hourly.py --years 5
    python ercot_hourly_model.py --json-out ercot_hourly_model.json
"""

import argparse
import json
import math
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

_HERE = Path(__file__).parent
_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_WEATHER_CACHE = _HERE / "api_cache" / "ercot_hourly_weather"
_LOCAL_TZ = "America/Chicago"

RAMP_HOURS = 3
RAMP_WINDOW = (14, 22)      # local hours, inclusive start, inclusive end
LAGS = (48, 168)

FEATURES = [
    "hour", "dow", "is_weekend", "is_holiday", "doy_sin", "doy_cos",
    "temp_f", "temp_f2", "cdd", "hdd", "temp_f_3h", "temp_f_24h_max",
    "temp_f_24h_min", "load_lag_48", "load_lag_168",
]


def _locations():
    """ERCOT_LOAD_LOCATIONS, loaded from its own file.

    Importing the temperature_modeling package pulls in the dashboard and LLM
    dependencies, which this script doesn't need.
    """
    import importlib.util
    path = _HERE / "src" / "temperature_modeling" / "ercot.py"
    spec = importlib.util.spec_from_file_location("_ercot_locations", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ERCOT_LOAD_LOCATIONS


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def load_history(path):
    """Read the collector CSV into an hourly UTC-indexed frame."""
    df = pd.read_csv(path)
    df["utc"] = pd.to_datetime(df["utc_hour"], format="%Y-%m-%dT%H", utc=True)
    df = df.set_index("utc").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[["load_mw", "wind_mw", "solar_mw", "net_load_mw"]].astype(float)


def weighted_temp_f(temps_c, locations):
    """{label: Series of deg C} -> population-weighted Series in deg F.

    Each hour is weighted only over the locations that report it, so one
    missing city doesn't drop the hour.
    """
    num = None
    den = None
    for loc in locations:
        s = temps_c.get(loc["label"])
        if s is None:
            continue
        f = s * 9.0 / 5.0 + 32.0
        w = f.notna().astype(float) * loc["weight"]
        part = f.fillna(0.0) * w
        num = part if num is None else num.add(part, fill_value=0.0)
        den = w if den is None else den.add(w, fill_value=0.0)
    if num is None:
        raise ValueError("no location temperatures")
    out = num / den.replace(0.0, np.nan)
    return out.rename("temp_f")


def build_features(df, temp_f):
    """Hourly load frame + weighted temperature -> feature frame.

    Rows keep NaN where a lag or the temperature is missing; the caller drops
    them before fitting.
    """
    idx = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    out = pd.DataFrame(index=idx)
    out["load_mw"] = df["load_mw"].reindex(idx)
    out["temp_f"] = temp_f.reindex(idx)

    local = idx.tz_convert(_LOCAL_TZ)
    out["hour"] = local.hour
    out["dow"] = local.dayofweek
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    out["local_date"] = local.date
    try:
        from pandas.tseries.holiday import USFederalHolidayCalendar
        hol = USFederalHolidayCalendar().holidays(
            start=local.min().tz_localize(None).normalize(),
            end=local.max().tz_localize(None).normalize())
        hol_dates = set(d.date() for d in hol)
    except Exception:  # pragma: no cover
        hol_dates = set()
    out["is_holiday"] = [int(d in hol_dates) for d in out["local_date"]]
    doy = local.dayofyear.to_numpy()
    out["doy_sin"] = np.sin(2 * math.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * math.pi * doy / 365.25)

    t = out["temp_f"]
    out["temp_f2"] = t ** 2
    out["cdd"] = (t - 65.0).clip(lower=0.0)
    out["hdd"] = (65.0 - t).clip(lower=0.0)
    out["temp_f_3h"] = t.rolling(3, min_periods=2).mean()
    out["temp_f_24h_max"] = t.rolling(24, min_periods=18).max()
    out["temp_f_24h_min"] = t.rolling(24, min_periods=18).min()
    for lag in LAGS:
        out["load_lag_%d" % lag] = out["load_mw"].shift(lag)
    return out


def time_split(feat, test_days):
    """Hold out the last `test_days` local days; train on everything before."""
    days = sorted(set(feat["local_date"]))
    if len(days) <= test_days:
        raise ValueError("need more than %d days of history" % test_days)
    cut = days[-test_days]
    is_test = np.array([d >= cut for d in feat["local_date"]])
    return feat[~is_test], feat[is_test]


def evening_ramp(day_loads, hours):
    """Largest rise over RAMP_HOURS within the local evening window.

    day_loads and hours are aligned sequences for one local day.
    Returns NaN when the window isn't fully covered.
    """
    by_hour = {int(h): v for h, v in zip(hours, day_loads) if v is not None and not pd.isna(v)}
    lo, hi = RAMP_WINDOW
    best = None
    for h in range(lo + RAMP_HOURS, hi + 1):
        a, b = by_hour.get(h - RAMP_HOURS), by_hour.get(h)
        if a is None or b is None:
            continue
        rise = b - a
        best = rise if best is None or rise > best else best
    return float("nan") if best is None else float(best)


def daily_stats(frame, col):
    """Per local day: peak MW, peak hour and evening ramp for one column.

    Only days with all 24 local hours (23 or 25 on clock changes are skipped)
    are scored, so a partial day can't fake a low peak.
    """
    rows = []
    for d, g in frame.groupby("local_date"):
        g = g.dropna(subset=[col])
        if len(g) != 24:
            continue
        i = g[col].to_numpy().argmax()
        rows.append({
            "local_date": d,
            "peak_mw": float(g[col].iloc[i]),
            "peak_hour": int(g["hour"].iloc[i]),
            "evening_ramp_mw": evening_ramp(g[col].tolist(), g["hour"].tolist()),
        })
    return pd.DataFrame(rows).set_index("local_date") if rows else pd.DataFrame()


def score(test, pred_col):
    """Hourly and daily skill of one prediction column against load_mw."""
    t = test.dropna(subset=["load_mw", pred_col])
    err = t[pred_col] - t["load_mw"]
    hourly = {
        "n_hours": int(len(t)),
        "mape": float((err.abs() / t["load_mw"]).mean() * 100),
        "mae_mw": float(err.abs().mean()),
        "bias_mw": float(err.mean()),
    }
    both = t[["local_date", "hour", "load_mw", pred_col]]
    act = daily_stats(both, "load_mw")
    prd = daily_stats(both, pred_col)
    days = act.index.intersection(prd.index)
    if len(days) == 0:
        return {"hourly": hourly, "daily": {"n_days": 0}}
    a, p = act.loc[days], prd.loc[days]
    hour_gap = (p["peak_hour"] - a["peak_hour"]).abs()
    hour_gap = np.minimum(hour_gap, 24 - hour_gap)
    ramp_ok = a["evening_ramp_mw"].notna() & p["evening_ramp_mw"].notna()
    daily = {
        "n_days": int(len(days)),
        "peak_mape": float(((p["peak_mw"] - a["peak_mw"]).abs() / a["peak_mw"]).mean() * 100),
        "peak_mae_mw": float((p["peak_mw"] - a["peak_mw"]).abs().mean()),
        "peak_hour_within_1h": float((hour_gap <= 1).mean()),
        "ramp_mae_mw": float((p.loc[ramp_ok, "evening_ramp_mw"]
                              - a.loc[ramp_ok, "evening_ramp_mw"]).abs().mean())
        if ramp_ok.any() else None,
    }
    return {"hourly": hourly, "daily": daily}


# ---------------------------------------------------------------------------
# Weather fetch (network)
# ---------------------------------------------------------------------------

def _year_chunks(start, end):
    cur = start
    while cur <= end:
        nxt = date(cur.year + 1, 1, 1)
        yield cur, min(end, nxt - timedelta(days=1))
        cur = nxt


def fetch_temps(start, end, session, refresh=False):
    """{label: hourly deg C Series} for every ERCOT location, from the archive."""
    _WEATHER_CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for loc in _locations():
        parts = []
        for s, e in _year_chunks(start, end):
            slug = loc["label"].replace(" ", "_")
            cache = _WEATHER_CACHE / ("%s_%s_%s.json" % (slug, s, e))
            if cache.exists() and not refresh:
                data = json.loads(cache.read_text(encoding="utf-8"))
            else:
                params = {
                    "latitude": loc["lat"], "longitude": loc["lon"],
                    "hourly": "temperature_2m", "timezone": "UTC",
                    "start_date": s.isoformat(), "end_date": e.isoformat(),
                }
                r = None
                for attempt in range(6):
                    try:
                        r = session.get(_ARCHIVE_URL, params=params, timeout=(15, 120))
                    except requests.RequestException:
                        time.sleep(15 * (attempt + 1))
                        continue
                    if r.status_code == 200:
                        break
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(15 * (attempt + 1))
                        continue
                    raise SystemExit("Open-Meteo HTTP %d: %s" % (r.status_code, r.text[:200]))
                if r is None or r.status_code != 200:
                    raise SystemExit("Open-Meteo: gave up after 6 tries")
                data = r.json()["hourly"]
                cache.write_text(json.dumps(data), encoding="utf-8")
            idx = pd.to_datetime(data["time"], utc=True)
            parts.append(pd.Series(data["temperature_2m"], index=idx, dtype=float))
        s = pd.concat(parts).sort_index()
        out[loc["label"]] = s[~s.index.duplicated(keep="last")]
        print("  weather %-18s %d h" % (loc["label"], len(out[loc["label"]])), flush=True)
    return out


# ---------------------------------------------------------------------------
# Train and score
# ---------------------------------------------------------------------------

def fit_and_score(feat, test_days, seed=0):
    import xgboost as xgb

    usable = feat.dropna(subset=FEATURES + ["load_mw"])
    train, test = time_split(usable, test_days)
    model = xgb.XGBRegressor(
        n_estimators=800, max_depth=7, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, random_state=seed, n_jobs=0,
    )
    model.fit(train[FEATURES], train["load_mw"])
    test = test.copy()
    test["pred_model"] = model.predict(test[FEATURES])
    test["pred_naive"] = test["load_lag_168"]
    result = {
        "train": {"first": str(train.index.min()), "last": str(train.index.max()),
                  "n_hours": int(len(train))},
        "test": {"first": str(test.index.min()), "last": str(test.index.max())},
        "model": score(test, "pred_model"),
        "naive_same_hour_last_week": score(test, "pred_naive"),
        "weather": "observed (ERA5 via Open-Meteo), not forecast",
        "lags_hours": list(LAGS),
    }
    imp = dict(zip(FEATURES, (float(v) for v in model.feature_importances_)))
    result["top_features"] = sorted(imp.items(), key=lambda kv: -kv[1])[:6]
    return model, result


def _markdown(res):
    m, n = res["model"], res["naive_same_hour_last_week"]
    lines = [
        "| | Hourly MAPE | Peak MAPE | Peak hour within 1 h | Evening ramp MAE (MW) |",
        "|---|---|---|---|---|",
    ]
    for name, r in (("Hourly model", m), ("Same hour last week", n)):
        d = r["daily"]
        lines.append("| %s | %.2f%% | %.2f%% | %.0f%% | %s |" % (
            name, r["hourly"]["mape"], d.get("peak_mape", float("nan")),
            100 * d.get("peak_hour_within_1h", float("nan")),
            "%.0f" % d["ramp_mae_mw"] if d.get("ramp_mae_mw") is not None else "n/a"))
    lines.append("")
    lines.append("Test window %s to %s, %d scored days. Weather is observed, so this is a "
                 "best case for the model itself." % (res["test"]["first"][:10],
                                                      res["test"]["last"][:10],
                                                      m["daily"].get("n_days", 0)))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--history", default=str(_HERE / "api_cache" / "ercot_hourly.csv"))
    ap.add_argument("--test-days", type=int, default=365)
    ap.add_argument("--json-out")
    ap.add_argument("--markdown-out")
    ap.add_argument("--model-out", default=str(_HERE / "api_cache" / "ercot_hourly_model.json"))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)

    df = load_history(args.history)
    print("History: %s to %s, %d hours" % (df.index.min(), df.index.max(), len(df)))
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})
    temps = fetch_temps(df.index.min().date(), df.index.max().date(), session, args.refresh)
    feat = build_features(df, weighted_temp_f(temps, _locations()))
    model, res = fit_and_score(feat, args.test_days)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    model.save_model(args.model_out)
    md = _markdown(res)
    print("\n" + md)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
