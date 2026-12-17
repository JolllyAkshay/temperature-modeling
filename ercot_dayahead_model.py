"""
Day-ahead hourly ERCOT load model, scored the way it would really be used.

ercot_hourly_model.py scores itself with observed weather and load lags of
48 h and more, so its numbers are a best case. This model is framed as a real
day-ahead forecast:

  - It is issued at 10 AM Central on the day before (when ERCOT's day-ahead
    market closes) for all 24 hours of the next day.
  - Load is known up to 2 hours before issue ("same-day load"): the latest
    hour, the last 24 hours against the same 24 hours a week earlier, and the
    most recent same hour of day.
  - Weather is a forecast, not observations: GFS 2 m temperature from the
    free Open-Meteo Previous Runs API, as predicted 48 hours before each
    hour ("day 2"), which every run had published by issue time. A fresher
    "day 1" run (predicted 24 hours before) is scored too; for hours after
    about 6 AM it comes from runs made after 10 AM, so it is slightly
    optimistic and labelled that way.

Scoring holds out the last --test-days local days. Nothing in the test
period is used for training: every model is fit only on days before it, and
each test feature uses load known at that day's issue time. On the same test
hours it compares:

  - this model (GFS day 2, the honest number)
  - this model with GFS day 1 (slightly optimistic)
  - the merged hourly model, fed GFS day 2 weather (its honest number)
  - the merged hourly model with observed weather (its earlier best case)
  - ERCOT's own day-ahead forecast as filed with EIA-930
  - same hour last week

Usage
    python collect_ercot_hourly.py --years 5
    python ercot_dayahead_model.py --json-out dayahead.json --markdown-out dayahead.md
"""

import argparse
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import ercot_hourly_model as base

_HERE = Path(__file__).parent
_PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
_GFS_CACHE = _HERE / "api_cache" / "ercot_gfs_previous_runs"
GFS_MODEL = "gfs_seamless"
GFS_FIRST_DAY = date(2021, 3, 23)   # GFS 2 m temperature archive starts here
LEADS = ("day1", "day2")

ISSUE_LOCAL_HOUR = 10    # forecast issued at 10:00 Central the day before
LAST_OBS_LAG_H = 2       # newest load hour known at issue

ISSUE_FEATURES = [
    "load_at_issue", "load_last24_mean", "load_last24_vs_week",
    "load_latest_same_hour", "hours_ahead",
]
FEATURES = base.FEATURES + ISSUE_FEATURES


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def issue_times(local_dates):
    """Local target dates -> (issue, last_obs) UTC timestamps for each date."""
    out = {}
    for d in sorted(set(local_dates)):
        prev = pd.Timestamp(d) - pd.Timedelta(days=1)
        issue = (prev + pd.Timedelta(hours=ISSUE_LOCAL_HOUR)).tz_localize(base._LOCAL_TZ)
        issue = issue.tz_convert("UTC")
        out[d] = (issue, issue - pd.Timedelta(hours=LAST_OBS_LAG_H))
    return out


def add_issue_features(feat):
    """Add load known at issue time to a base.build_features frame.

    Every value is read from hours at or before that day's last observed hour,
    so no feature can see the day being forecast.
    """
    out = feat.copy()
    load = out["load_mw"]
    times = issue_times(out["local_date"])
    per_day = {}
    for d, (issue, last_obs) in times.items():
        win = load.loc[last_obs - pd.Timedelta(hours=23):last_obs]
        wk = load.loc[last_obs - pd.Timedelta(hours=168 + 23):last_obs - pd.Timedelta(hours=168)]
        at = load.get(last_obs, np.nan)
        m24 = win.mean() if win.count() >= 20 else np.nan
        w24 = wk.mean() if wk.count() >= 20 else np.nan
        per_day[d] = (issue, last_obs, at, m24, m24 / w24 if w24 and not np.isnan(w24) else np.nan)

    issue_col, last_col, at_col, m24_col, ratio_col = [], [], [], [], []
    for d in out["local_date"]:
        issue, last_obs, at, m24, ratio = per_day[d]
        issue_col.append(issue)
        last_col.append(last_obs)
        at_col.append(at)
        m24_col.append(m24)
        ratio_col.append(ratio)
    issue_s = pd.Series(issue_col, index=out.index)
    last_s = pd.Series(last_col, index=out.index)
    out["load_at_issue"] = at_col
    out["load_last24_mean"] = m24_col
    out["load_last24_vs_week"] = ratio_col
    out["hours_ahead"] = ((out.index.to_series() - issue_s) / pd.Timedelta(hours=1)).to_numpy()

    back24 = out.index - pd.Timedelta(hours=24)
    back48 = out.index - pd.Timedelta(hours=48)
    use24 = back24 <= last_s.to_numpy()
    same = np.where(use24, load.reindex(back24).to_numpy(), load.reindex(back48).to_numpy())
    out["load_latest_same_hour"] = same
    return out


def parse_previous_runs(payload):
    """Open-Meteo Previous Runs JSON -> {lead: hourly deg C Series}."""
    hourly = payload.get("hourly", {})
    idx = pd.to_datetime(hourly.get("time", []), utc=True)
    out = {}
    for lead in LEADS:
        vals = hourly.get("temperature_2m_previous_%s" % lead)
        if vals is not None:
            out[lead] = pd.Series(vals, index=idx, dtype=float)
    return out


def ercot_official_series(rows):
    """EIA-930 rows for ERCO -> hourly Series of ERCOT's day-ahead forecast (DF)."""
    vals = {}
    for r in rows:
        if r.get("type") != "DF" or r.get("value") is None:
            continue
        try:
            vals[r["period"]] = float(r["value"])
        except (TypeError, ValueError):
            continue
    if not vals:
        return pd.Series(dtype=float, name="pred_ercot")
    s = pd.Series(vals)
    s.index = pd.to_datetime(s.index, format="%Y-%m-%dT%H", utc=True)
    return s.sort_index().rename("pred_ercot")


def common_rows(test, cols):
    """Rows where load and every prediction exist, so all score on the same hours."""
    return test.dropna(subset=["load_mw"] + list(cols))


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

def _get(session, url, params, label, attempts=6):
    last = None
    for attempt in range(attempts):
        try:
            r = session.get(url, params=params, timeout=(15, 120))
        except requests.RequestException as exc:
            last = type(exc).__name__
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            last = "HTTP %d" % r.status_code
            time.sleep(15 * (attempt + 1))
            continue
        raise SystemExit("%s HTTP %d: %s" % (label, r.status_code, r.text[:200]))
    raise SystemExit("%s: gave up after %d tries (last: %s)" % (label, attempts, last))


def fetch_gfs_temps(start, end, session, refresh=False):
    """{lead: {label: hourly deg C Series}} of GFS forecasts for every location."""
    _GFS_CACHE.mkdir(parents=True, exist_ok=True)
    start = max(start, GFS_FIRST_DAY)
    out = {lead: {} for lead in LEADS}
    for loc in base._locations():
        parts = {lead: [] for lead in LEADS}
        for s, e in base._year_chunks(start, end):
            slug = loc["label"].replace(" ", "_")
            cache = _GFS_CACHE / ("%s_%s_%s.json" % (slug, s, e))
            if cache.exists() and not refresh:
                payload = json.loads(cache.read_text(encoding="utf-8"))
            else:
                params = {
                    "latitude": loc["lat"], "longitude": loc["lon"],
                    "hourly": ",".join("temperature_2m_previous_%s" % l for l in LEADS),
                    "models": GFS_MODEL, "timezone": "UTC",
                    "start_date": s.isoformat(), "end_date": e.isoformat(),
                }
                payload = _get(session, _PREVIOUS_RUNS_URL, params, "Open-Meteo previous runs").json()
                cache.write_text(json.dumps(payload), encoding="utf-8")
            for lead, ser in parse_previous_runs(payload).items():
                parts[lead].append(ser)
        for lead in LEADS:
            if parts[lead]:
                ser = pd.concat(parts[lead]).sort_index()
                out[lead][loc["label"]] = ser[~ser.index.duplicated(keep="last")]
        print("  GFS %-18s day1 %d h, day2 %d h" % (
            loc["label"],
            out["day1"].get(loc["label"], pd.Series(dtype=float)).notna().sum(),
            out["day2"].get(loc["label"], pd.Series(dtype=float)).notna().sum()), flush=True)
    return out


# ---------------------------------------------------------------------------
# Train and score
# ---------------------------------------------------------------------------

def _xgb(seed):
    import xgboost as xgb
    return xgb.XGBRegressor(
        n_estimators=800, max_depth=7, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, random_state=seed, n_jobs=0,
    )


def _test_cut(feat, test_days):
    days = sorted(set(feat["local_date"]))
    if len(days) <= test_days:
        raise ValueError("need more than %d days of history" % test_days)
    return days[-test_days]


def fit_dayahead(feat, cut, seed=0):
    """Fit on days before cut; return (model, train frame)."""
    usable = feat.dropna(subset=FEATURES + ["load_mw"])
    train = usable[np.array([d < cut for d in usable["local_date"]])]
    model = _xgb(seed)
    model.fit(train[FEATURES], train["load_mw"])
    return model, train


def run(df, temps_observed, gfs, official, test_days, seed=0):
    """All variants on one held-out window. Returns (models, result dict)."""
    locs = base._locations()
    obs = base.build_features(df, base.weighted_temp_f(temps_observed, locs))
    fc = {lead: add_issue_features(base.build_features(df, base.weighted_temp_f(gfs[lead], locs)))
          for lead in LEADS}
    cut = _test_cut(obs, test_days)

    # Merged hourly model: train on observed weather before the cut.
    usable = obs.dropna(subset=base.FEATURES + ["load_mw"])
    old_train = usable[np.array([d < cut for d in usable["local_date"]])]
    old = _xgb(seed)
    old.fit(old_train[base.FEATURES], old_train["load_mw"])

    new = {}
    trains = {}
    for lead in LEADS:
        new[lead], trains[lead] = fit_dayahead(fc[lead], cut, seed)

    test = fc["day2"][np.array([d >= cut for d in fc["day2"]["local_date"]])].copy()
    ok2 = test[FEATURES].notna().all(axis=1)
    test["pred_new_day2"] = np.nan
    test.loc[ok2, "pred_new_day2"] = new["day2"].predict(test.loc[ok2, FEATURES])

    t1 = fc["day1"].loc[test.index]
    ok1 = t1[FEATURES].notna().all(axis=1)
    test["pred_new_day1"] = np.nan
    test.loc[ok1, "pred_new_day1"] = new["day1"].predict(t1.loc[ok1, FEATURES])

    ok_old_fc = test[base.FEATURES].notna().all(axis=1)
    test["pred_old_gfs_day2"] = np.nan
    test.loc[ok_old_fc, "pred_old_gfs_day2"] = old.predict(test.loc[ok_old_fc, base.FEATURES])

    to = obs.loc[test.index]
    ok_obs = to[base.FEATURES].notna().all(axis=1)
    test["pred_old_observed"] = np.nan
    test.loc[ok_obs, "pred_old_observed"] = old.predict(to.loc[ok_obs, base.FEATURES])

    test["pred_ercot"] = official.reindex(test.index)
    test["pred_naive"] = test["load_lag_168"]

    variants = [
        ("pred_new_day2", "New model, GFS day 2 (honest)"),
        ("pred_new_day1", "New model, GFS day 1 (slightly optimistic)"),
        ("pred_old_gfs_day2", "Merged model, GFS day 2"),
        ("pred_old_observed", "Merged model, observed weather (best case)"),
        ("pred_ercot", "ERCOT's own day-ahead"),
        ("pred_naive", "Same hour last week"),
    ]
    have = [c for c, _ in variants if test[c].notna().any()]
    scored = common_rows(test, have)
    result = {
        "issue": "%02d:00 Central the day before; load known to %d h before issue"
                 % (ISSUE_LOCAL_HOUR, LAST_OBS_LAG_H),
        "test": {"first_day": str(cut), "last_day": str(max(test["local_date"])),
                 "scored_hours": int(len(scored))},
        "train": {lead: {"first": str(trains[lead].index.min()),
                         "last": str(trains[lead].index.max()),
                         "n_hours": int(len(trains[lead]))} for lead in LEADS},
        "train_merged_model": {"first": str(old_train.index.min()),
                               "last": str(old_train.index.max()),
                               "n_hours": int(len(old_train))},
        "variants": [],
    }
    for col, label in variants:
        if col in have:
            result["variants"].append({"name": label, "column": col, **base.score(scored, col)})
    imp = dict(zip(FEATURES, (float(v) for v in new["day2"].feature_importances_)))
    result["top_features"] = sorted(imp.items(), key=lambda kv: -kv[1])[:8]
    return {"new_day2": new["day2"], "new_day1": new["day1"], "merged": old}, result


def markdown(res):
    lines = [
        "| Forecast | Hourly MAPE | Peak MAPE | Peak hour within 1 h | Evening ramp MAE (MW) |",
        "|---|---|---|---|---|",
    ]
    for v in res["variants"]:
        d = v["daily"]
        lines.append("| %s | %.2f%% | %s | %s | %s |" % (
            v["name"], v["hourly"]["mape"],
            "%.2f%%" % d["peak_mape"] if "peak_mape" in d else "n/a",
            "%.0f%%" % (100 * d["peak_hour_within_1h"]) if "peak_hour_within_1h" in d else "n/a",
            "%.0f" % d["ramp_mae_mw"] if d.get("ramp_mae_mw") is not None else "n/a"))
    lines += ["", "Issued %s. Test days %s to %s, %d hours scored, the same hours for every row. "
              "Every model was trained only on days before the test window."
              % (res["issue"], res["test"]["first_day"], res["test"]["last_day"],
                 res["test"]["scored_hours"])]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--history", default=str(_HERE / "api_cache" / "ercot_hourly.csv"))
    ap.add_argument("--test-days", type=int, default=365)
    ap.add_argument("--json-out")
    ap.add_argument("--markdown-out")
    ap.add_argument("--model-out", default=str(_HERE / "api_cache" / "ercot_dayahead_model.json"))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)

    from benchmark_official_forecast import fetch_eia_hourly

    df = base.load_history(args.history)
    first, last = df.index.min().date(), df.index.max().date()
    print("History: %s to %s, %d hours" % (df.index.min(), df.index.max(), len(df)))
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})
    observed = base.fetch_temps(first, last, session, args.refresh)
    gfs = fetch_gfs_temps(first, last, session, args.refresh)
    rows = fetch_eia_hourly("ERCO", last - timedelta(days=args.test_days + 7), last,
                            session, os.environ.get("EIA_API_KEY", "DEMO_KEY"), args.refresh)
    official = ercot_official_series(rows)
    print("ERCOT day-ahead forecast: %d hours" % len(official))

    models, res = run(df, observed, gfs, official, args.test_days)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    models["new_day2"].save_model(args.model_out)
    md = markdown(res)
    print("\n" + md)
    print("\nTop features: " + ", ".join("%s %.2f" % kv for kv in res["top_features"]))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
