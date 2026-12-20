"""
Hourly load models with the recency effect for all 7 grids, backtested at
real lead times against the current daily forecaster.

Why
    The live forecaster predicts one number per day from that day's mean,
    high and low temperature. Load also answers to the hours just before:
    a hot afternoon after a hot night, or a cold morning after a cold week,
    draws more than the same temperature after mild weather. Wang, Liu and
    Hong (IJF 2016, "Electric load forecasting with recency effect") cut
    hourly error by roughly 18-20% against their benchmark by adding lagged
    hourly temperatures and moving averages of the past days. This script
    tests that idea on each grid, with dew point, wind and cloud too.

Arms, scored on the same days for every grid
    hourly_base     XGBoost per grid: local hour, weekday, holiday, season,
                    and this hour's temperature, dew point, wind and cloud.
    hourly_recency  the same plus the recent hours: temperature 1-6, 8, 12,
                    24 and 48 hours back, the mean of each of the last three
                    days, 24 h high and low, 3 h means, 24 h dew point mean,
                    3 h wind and cloud means.
    daily_current   the live daily model (LoadCorrectionModel), refit on the
                    same training days from its own training file and
                    replayed with the same forecast weather.
    iso_official    the grid operator's own day-ahead forecast (EIA-930 DF),
                    lead 1 only.
    Each model arm is also scored with the live 28-day level correction
    (sum actual / sum lead-1 prediction, days issue-29..issue-2, at least 7
    days, capped 0.90-1.10), on the grids where it is live.

Honesty
    - Train on days before the test window only; score the last --score-days
      days. The 35 days in between are unseen by every model and are used only
      to warm up the level correction.
    - Training uses observed weather (ERA5, Open-Meteo archive), as the live
      daily model does; the previous-runs archive only has GFS dew point, wind
      and cloud from 2025. Scoring uses forecast weather (GFS, Open-Meteo
      previous-runs archive): at lead N every hour, including the lagged
      hours, comes from the forecast made N days before it. That makes the
      lags staler than they would really be, so lead 3 and 7 numbers are
      conservative.
    - Hourly models use no load at all, so nothing feeds back on itself at
      long leads. The daily model keeps its load lags, seeded with actual
      daily load up to the issue day, as in the live forecast.
    - Each arm is scored against the series it forecasts: hourly models
      against EIA-930 hourly demand (local-day means for the daily score),
      the daily model against the actuals in its own training file.
    - Weather is the grid-weighted mean of each grid's --locations-per-grid
      most heavily weighted cities (weights renormalised), the same cities for
      every arm, to keep inside Open-Meteo's free allowance.

Open-Meteo's free tier is non-commercial and rate limited. Calls are cached
on disk, paced, and stop at --max-calls; rerunning resumes from the cache.

Usage
    python hourly_recency_model.py --probe-only
    python hourly_recency_model.py --iso pjm --iso ercot
    python hourly_recency_model.py            # all 7 grids
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

_HERE = Path(__file__).parent

PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CACHE_DIR = _HERE / "api_cache" / "hourly_recency"
OUT_DIR = _HERE / "results" / "hourly_recency"

ALL_ISOS = ["pjm", "ercot", "miso", "caiso", "nyiso", "isone", "spp"]
TZ = {
    "pjm": "America/New_York", "nyiso": "America/New_York", "isone": "America/New_York",
    "ercot": "America/Chicago", "miso": "America/Chicago", "spp": "America/Chicago",
    "caiso": "America/Los_Angeles",
}
LEVEL_CORRECTED = frozenset({"pjm", "ercot", "miso", "nyiso", "spp"})  # as live

WEATHER_MODEL = "gfs_seamless"
VARS = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "cloud_cover"]
SCORED_LEADS = (1, 3, 7)      # every variable at these leads
TEMP_LEADS = tuple(range(1, 8))  # temperature at every lead (the daily model's horizon)
WARMUP_DAYS = 35

LC_WINDOW, LC_MIN_DAYS, LC_END_LAG = 28, 7, 2
LC_MIN, LC_MAX = 0.90, 1.10

BASE_FEATURES = [
    "hour", "dow", "is_weekend", "is_holiday", "doy_sin", "doy_cos",
    "temp_f", "dew_f", "wind", "cloud",
]
RECENCY_FEATURES = BASE_FEATURES + [
    "temp_lag1", "temp_lag2", "temp_lag3", "temp_lag4", "temp_lag5", "temp_lag6",
    "temp_lag8", "temp_lag12", "temp_lag24", "temp_lag48",
    "temp_ma3", "temp_day1", "temp_day2", "temp_day3", "temp_max24", "temp_min24",
    "dew_ma24", "wind_ma3", "cloud_ma3",
]
TEMP_LAGS = (1, 2, 3, 4, 5, 6, 8, 12, 24, 48)


class BudgetExhausted(Exception):
    pass


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def top_locations(locations, k):
    """The k most heavily weighted locations, weights renormalised to sum 1."""
    keep = sorted(locations, key=lambda l: -float(l.get("weight", 1.0)))[:k]
    tot = sum(float(l.get("weight", 1.0)) for l in keep)
    return [dict(l, weight=float(l.get("weight", 1.0)) / tot) for l in keep]


def weight_calls(n_vars, n_days):
    """Open-Meteo's weighted call count: once per 10 variables and per 14 days."""
    return max(1.0, n_vars / 10.0) * max(1.0, n_days / 14.0)


def column(var, lead):
    return "%s_previous_day%d" % (var, lead)


def parse_hourly(payload, columns):
    """Open-Meteo JSON -> UTC-indexed DataFrame with the requested columns."""
    h = payload.get("hourly", {}) or {}
    idx = pd.to_datetime(h.get("time", []), utc=True)
    data = {c: pd.to_numeric(pd.Series(h.get(c, [None] * len(idx)), index=idx), errors="coerce")
            for c in columns}
    return pd.DataFrame(data, index=idx)


def weighted_series(frames, locations, col):
    """{label: DataFrame} -> grid-weighted hourly Series for one column.

    Each hour is weighted over the locations that report it, so one missing
    city doesn't drop the hour.
    """
    num = den = None
    for loc in locations:
        f = frames.get(loc["label"])
        if f is None or col not in f:
            continue
        s = f[col].astype(float)
        w = s.notna().astype(float) * loc["weight"]
        part = s.fillna(0.0) * w
        num = part if num is None else num.add(part, fill_value=0.0)
        den = w if den is None else den.add(w, fill_value=0.0)
    if num is None:
        return pd.Series(dtype=float)
    return num / den.replace(0.0, np.nan)


def grid_weather(frames, locations, lead, lead_other=None):
    """Grid-weighted hourly weather in model units for one forecast lead.

    temp_f and dew_f in deg F, wind in km/h, cloud in %. Temperature comes
    from `lead`; the other variables from `lead_other` (default: the same).
    """
    lo = lead if lead_other is None else lead_other
    t = weighted_series(frames, locations, column("temperature_2m", lead))
    out = pd.DataFrame({"temp_f": t * 9.0 / 5.0 + 32.0})
    out["dew_f"] = weighted_series(frames, locations, column("dew_point_2m", lo)) * 9.0 / 5.0 + 32.0
    out["wind"] = weighted_series(frames, locations, column("wind_speed_10m", lo))
    out["cloud"] = weighted_series(frames, locations, column("cloud_cover", lo))
    return out.sort_index()


def _holidays(local_idx):
    try:
        from pandas.tseries.holiday import USFederalHolidayCalendar
        hol = USFederalHolidayCalendar().holidays(
            start=local_idx.min().tz_localize(None).normalize() - pd.Timedelta(days=1),
            end=local_idx.max().tz_localize(None).normalize() + pd.Timedelta(days=1))
        return set(d.date() for d in hol)
    except Exception:  # pragma: no cover
        return set()


def build_features(wx, tz, load=None):
    """Hourly weather frame (UTC index) -> feature frame on a full hourly grid.

    Lags and moving averages look only backwards in the same weather series.
    Rows keep NaN where history is short; callers drop them.
    """
    idx = pd.date_range(wx.index.min(), wx.index.max(), freq="h", tz="UTC")
    w = wx.reindex(idx)
    out = pd.DataFrame(index=idx)
    if load is not None:
        out["load_mw"] = load.reindex(idx)
    local = idx.tz_convert(tz)
    out["hour"] = local.hour
    out["dow"] = local.dayofweek
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    out["local_date"] = local.date
    hol = _holidays(local)
    out["is_holiday"] = [int(d in hol) for d in out["local_date"]]
    doy = local.dayofyear.to_numpy()
    out["doy_sin"] = np.sin(2 * math.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * math.pi * doy / 365.25)

    t = w["temp_f"]
    out["temp_f"] = t
    out["dew_f"] = w["dew_f"]
    out["wind"] = w["wind"]
    out["cloud"] = w["cloud"]
    for k in TEMP_LAGS:
        out["temp_lag%d" % k] = t.shift(k)
    out["temp_ma3"] = t.rolling(3, min_periods=3).mean()
    past = t.shift(1)
    out["temp_day1"] = past.rolling(24, min_periods=20).mean()
    out["temp_day2"] = past.shift(24).rolling(24, min_periods=20).mean()
    out["temp_day3"] = past.shift(48).rolling(24, min_periods=20).mean()
    out["temp_max24"] = t.rolling(24, min_periods=20).max()
    out["temp_min24"] = t.rolling(24, min_periods=20).min()
    out["dew_ma24"] = w["dew_f"].rolling(24, min_periods=20).mean()
    out["wind_ma3"] = w["wind"].rolling(3, min_periods=3).mean()
    out["cloud_ma3"] = w["cloud"].rolling(3, min_periods=3).mean()
    return out


def daily_means(frame, col, min_hours=22):
    """Local-day mean of one column over hours where it and load_mw both exist."""
    t = frame.dropna(subset=[col, "load_mw"])
    g = t.groupby("local_date")
    n = g[col].count()
    keep = n[n >= min_hours].index
    return g[col].mean().loc[keep], g["load_mw"].mean().loc[keep]


def daily_truth(load, tz, min_hours=22):
    """Hourly load Series (UTC) -> {local date: mean MW} for near-whole days."""
    s = load.dropna()
    if s.empty:
        return {}
    d = pd.Series(s.to_numpy(), index=s.index.tz_convert(tz).date)
    g = d.groupby(level=0)
    n, m = g.count(), g.mean()
    return {k: float(m[k]) for k in n.index if n[k] >= min_hours}


def extend_actuals(own, other, before):
    """Fill days missing from `own` with `other` scaled to `own`'s level.

    The scale is the median own/other ratio over days before `before` that
    both have, so nothing from the scored window sets it. Returns (merged,
    ratio, days used); ratio None (and own unchanged) without 30 shared days.
    """
    shared = [d for d in own if d in other and d < before and other[d] > 0]
    if len(shared) < 30:
        return dict(own), None, len(shared)
    ratio = float(np.median([own[d] / other[d] for d in shared]))
    merged = {d: v * ratio for d, v in other.items()}
    merged.update(own)
    return merged, ratio, len(shared)


def peak_hours(load, tz):
    """Mean local hour-of-day profile's peak hour in January and July."""
    s = load.dropna()
    if s.empty:
        return {}
    loc = s.index.tz_convert(tz)
    df = pd.DataFrame({"v": s.to_numpy(), "m": loc.month, "h": loc.hour})
    out = {}
    for m, name in ((1, "jan"), (7, "jul")):
        prof = df[df["m"] == m].groupby("h")["v"].mean()
        if len(prof) == 24:
            out[name] = int(prof.idxmax())
    return out


def daily_stats_local(series, tz):
    """Hourly UTC Series -> {local date: (mean, max, min)} for full-ish days."""
    s = series.dropna()
    if s.empty:
        return {}
    local = s.index.tz_convert(tz)
    df = pd.DataFrame({"v": s.to_numpy(), "d": local.date})
    g = df.groupby("d")["v"]
    n, mean, mx, mn = g.count(), g.mean(), g.max(), g.min()
    return {d: (float(mean[d]), float(mx[d]), float(mn[d])) for d in n.index if n[d] >= 20}


def level_factor(pred_lead1, actual, issue):
    """Live-style level factor at an issue date.

    pred_lead1 and actual map date -> daily mean MW. Uses days
    issue-29 .. issue-2 where both exist; factor 1.0 below LC_MIN_DAYS days.
    """
    end = issue - timedelta(days=LC_END_LAG)
    days = [end - timedelta(days=k) for k in range(LC_WINDOW)]
    pairs = [(pred_lead1[d], actual[d]) for d in days if d in pred_lead1 and d in actual]
    if len(pairs) < LC_MIN_DAYS:
        return 1.0
    p = sum(a for a, _ in pairs)
    a = sum(b for _, b in pairs)
    if p <= 0:
        return 1.0
    return float(min(LC_MAX, max(LC_MIN, a / p)))


def metrics(pred, actual):
    """MAPE %, MAE and bias (MW) over the keys present in both."""
    keys = [k for k in pred if k in actual and actual[k] and not pd.isna(pred[k])]
    if not keys:
        return None
    e = np.array([pred[k] - actual[k] for k in keys], dtype=float)
    a = np.array([actual[k] for k in keys], dtype=float)
    return {"n": len(keys), "mape": round(float(np.mean(np.abs(e) / a) * 100), 3),
            "mae": round(float(np.mean(np.abs(e))), 1), "bias": round(float(np.mean(e)), 1)}


def daily_peak_mape(frame, col):
    """Mean absolute % error of each local day's peak hour load (24-hour days only)."""
    t = frame.dropna(subset=[col, "load_mw"])
    g = t.groupby("local_date")
    n = g[col].count()
    full = n[n >= 23].index
    p = g[col].max().loc[full]
    a = g["load_mw"].max().loc[full]
    if len(a) == 0:
        return None
    return round(float(((p - a).abs() / a).mean() * 100), 3)


# ---------------------------------------------------------------------------
# Open-Meteo: paced, budgeted, cached
# ---------------------------------------------------------------------------

class Client:
    def __init__(self, per_minute=450, per_hour=2500, max_calls=4500):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "temperature-modeling-backtest/1.0"
        self.per_minute, self.per_hour, self.max_calls = per_minute, per_hour, max_calls
        self.minute, self.hour = deque(), deque()
        self.used = 0.0
        self.cached = 0

    def _pace(self, w):
        while True:
            now = time.time()
            while self.minute and now - self.minute[0][0] > 60:
                self.minute.popleft()
            while self.hour and now - self.hour[0][0] > 3600:
                self.hour.popleft()
            m = sum(x for _, x in self.minute)
            h = sum(x for _, x in self.hour)
            if m + w <= self.per_minute and h + w <= self.per_hour:
                self.minute.append((now, w))
                self.hour.append((now, w))
                self.used += w
                return
            wait = (61 - (now - self.minute[0][0])) if m + w > self.per_minute \
                else (3605 - (now - self.hour[0][0]))
            print("      pacing: waiting %.0f s (%.0f weighted calls used)" % (wait, self.used),
                  flush=True)
            time.sleep(max(wait, 1))

    def get(self, params, key, n_vars, n_days, url=PREV_RUNS_URL):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache = CACHE_DIR / (key + ".json")
        if cache.exists():
            self.cached += 1
            return json.loads(cache.read_text(encoding="utf-8"))
        w = weight_calls(n_vars, n_days)
        if self.used + w > self.max_calls:
            raise BudgetExhausted("budget of %d weighted calls used" % self.max_calls)
        for attempt in range(6):
            self._pace(w)
            try:
                r = self.s.get(url, params=params, timeout=180)
            except requests.RequestException as exc:
                print("      network error %s, retrying" % type(exc).__name__, flush=True)
                time.sleep(15 * (attempt + 1))
                continue
            if r.status_code == 200:
                data = r.json()
                cache.write_text(json.dumps(data), encoding="utf-8")
                return data
            text = r.text[:200]
            if r.status_code == 429:
                if "daily" in text.lower():
                    raise BudgetExhausted("Open-Meteo daily limit: " + text)
                wait = 3610 if "hour" in text.lower() else 65
                print("      HTTP 429 (%s), waiting %d s" % (text[:80], wait), flush=True)
                time.sleep(wait)
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(20 * (attempt + 1))
                continue
            return {"error": True, "status": r.status_code, "reason": text}
        return {"error": True, "status": "retries", "reason": "exhausted retries"}


def _slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).lower()


def _year_chunks(start, end):
    cur = start
    while cur <= end:
        nxt = date(cur.year + 1, 1, 1)
        yield cur, min(end, nxt - timedelta(days=1))
        cur = nxt


def fetch_location(client, iso, loc, start, end, columns, tag, observed=False):
    """Hourly frame for one location. With observed=True the columns are
    plain variable names read from the ERA5 archive, renamed to their day-1
    forecast names so training and scoring share one feature builder."""
    parts = []
    for s, e in _year_chunks(start, end):
        params = {"latitude": loc["lat"], "longitude": loc["lon"],
                  "hourly": ",".join(columns), "timezone": "UTC",
                  "start_date": s.isoformat(), "end_date": e.isoformat()}
        if not observed:
            params["models"] = WEATHER_MODEL
        d = client.get(params, "%s_%s_%s_%s_%s" % (iso, _slug(loc["label"]), tag, s, e),
                       len(columns), (e - s).days + 1,
                       url=ARCHIVE_URL if observed else PREV_RUNS_URL)
        if d.get("error"):
            print("      %s %s %s..%s: %s" % (iso, loc["label"], s, e, d.get("reason")), flush=True)
            continue
        f = parse_hourly(d, columns)
        if observed:
            f = f.rename(columns={c: column(c, 1) for c in columns})
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=[column(c, 1) for c in columns] if observed else columns)
    f = pd.concat(parts).sort_index()
    return f[~f.index.duplicated(keep="last")]


def probe(client, loc):
    """Share of non-null day-1 values per variable in one January week a year."""
    cols = [column(v, 1) for v in VARS]
    out = {}
    for y in (2025, 2026):
        s, e = date(y, 1, 10), date(y, 1, 16)
        d = client.get({
            "latitude": loc["lat"], "longitude": loc["lon"], "models": WEATHER_MODEL,
            "hourly": ",".join(cols), "timezone": "UTC",
            "start_date": s.isoformat(), "end_date": e.isoformat(),
        }, "probe_%d" % y, len(cols), 7)
        if d.get("error"):
            out[y] = {"error": d.get("reason")}
            continue
        f = parse_hourly(d, cols)
        out[y] = {v: round(float(f[column(v, 1)].notna().mean()), 3) for v in VARS}
    return out


def first_full_year(pr):
    for y in sorted(pr):
        rec = pr[y]
        if all(isinstance(rec.get(v), float) and rec[v] > 0.9 for v in VARS):
            return y
    return None


# ---------------------------------------------------------------------------
# Data per grid
# ---------------------------------------------------------------------------

def load_all_locations():
    from archive_ensemble_members import load_locations
    return load_locations(str(_HERE))


def _quarters(start, end):
    cur = start
    while cur <= end:
        q_end = (pd.Timestamp(cur) + pd.offsets.QuarterEnd(0)).date()
        yield cur, min(end, q_end)
        cur = q_end + timedelta(days=1)


OPERATOR_DIR = _HERE / "api_cache" / "operator_hourly"
ERCOT_HISTORY = _HERE / "api_cache" / "ercot_hourly.csv"
_EIA_API_REFUSED = {"flag": False}
LOAD_SOURCE = {}


def saved_hourly(iso):
    """Hourly load saved by earlier steps, as EIA-style rows (type D), or [].

    ERCOT: the 5-year EIA-930 history collect_ercot_hourly.py saved on Dec 17
    (an artifact of that run). Others: the operators' own data from
    collect_operator_hourly.py. PJM has neither.
    """
    from benchmark_official_forecast import EIA_RESPONDENT
    paths = [ERCOT_HISTORY] if iso == "ercot" else sorted(OPERATOR_DIR.glob("%s_*.csv" % iso))
    paths = [p for p in paths if p.exists()]
    if not paths:
        return []
    f = pd.concat([pd.read_csv(p, usecols=["utc_hour", "load_mw"]) for p in paths])
    f = f.dropna()
    LOAD_SOURCE[iso] = ("EIA-930 history saved Dec 17" if iso == "ercot"
                        else "grid operator's own data (gridstatus)")
    return [{"respondent": EIA_RESPONDENT[iso], "type": "D", "period": str(h), "value": float(v)}
            for h, v in zip(f["utc_hour"], f["load_mw"])]


def eia_load(iso, start, end, attempts=2):
    """EIA-930 hourly demand (D) and the operator's day-ahead forecast (DF).

    Tries the EIA API a quarter at a time (each cached). EIA's edge has been
    answering GitHub's runners with "Access Denied" since Dec 18, 2026 (its
    bulk files too); once it does, load comes from saved_hourly() and the
    operator's own day-ahead forecast is not scored.
    """
    from benchmark_official_forecast import EIA_RESPONDENT, fetch_eia_hourly, hourly_by_type
    resp = EIA_RESPONDENT[iso]
    rows = None
    if not _EIA_API_REFUSED["flag"]:
        s = requests.Session()
        s.headers["User-Agent"] = "temperature-modeling/1.0"
        key = os.environ.get("EIA_API_KEY", "DEMO_KEY")
        rows = []
        for a, b in _quarters(start, end):
            got = None
            for attempt in range(attempts):
                try:
                    got = fetch_eia_hourly(resp, a, b, s, key)
                    break
                except SystemExit as exc:
                    print("    EIA API refused %s %s..%s (%s)" % (iso, a, b, str(exc)[:40]),
                          flush=True)
                    time.sleep(20)
            if got is None:
                _EIA_API_REFUSED["flag"] = True
                rows = None
                print("    EIA API refused; using saved operator / ERCOT history", flush=True)
                break
            rows.extend(got)
    if rows is None:
        rows = saved_hourly(iso)
        if not rows:
            raise RuntimeError("EIA refuses this runner and no saved hourly load for %s" % iso)
    else:
        LOAD_SOURCE[iso] = "EIA-930 API"
    by = hourly_by_type(rows)

    def ser(d):
        if not d:
            return pd.Series(dtype=float)
        x = pd.Series(d)
        x.index = pd.to_datetime(x.index, format="%Y-%m-%dT%H", utc=True)
        x = x.sort_index()
        x = x[~x.index.duplicated(keep="last")]
        return x[(x.index >= pd.Timestamp(start, tz="UTC"))
                 & (x.index < pd.Timestamp(end + timedelta(days=1), tz="UTC")) & (x > 0)]
    return ser(by.get("D")), ser(by.get("DF"))


def windows(end, score_days, train_years, first_year):
    score_start = end - timedelta(days=score_days - 1)
    test_start = score_start - timedelta(days=WARMUP_DAYS)
    train_start = max(date(first_year, 1, 1), test_start - timedelta(days=int(365.25 * train_years)))
    return train_start, test_start, score_start


def fetch_grid_weather(client, iso, locs, train_start, test_start, end):
    """Per-location frames: observed (ERA5) weather for training, under the
    day-1 column names, and the forecast leads from test_start-12 days. The
    previous-runs archive only has GFS dew point, wind and cloud from 2025,
    too short to train on, so the hourly models learn from observed weather
    and are scored with forecasts, like the live daily model."""
    test_cols = sorted(set([column(v, l) for v in VARS for l in SCORED_LEADS]
                           + [column("temperature_2m", l) for l in TEMP_LEADS]))
    train_cols = list(VARS)
    frames = {}
    for i, loc in enumerate(locs, 1):
        tr = fetch_location(client, iso, loc, train_start, test_start - timedelta(days=1),
                            train_cols, "era5", observed=True)
        te = fetch_location(client, iso, loc, test_start - timedelta(days=12), end,
                            test_cols, "test")
        f = pd.concat([tr, te]).sort_index()
        f = f.groupby(level=0).last()   # test fetch wins where they overlap
        frames[loc["label"]] = f
        print("    [%d/%d] %s: %d h (%.0f weighted calls so far)"
              % (i, len(locs), loc["label"], len(f), client.used), flush=True)
    return frames


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _xgb(seed=0):
    import xgboost as xgb
    return xgb.XGBRegressor(
        n_estimators=700, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, random_state=seed, n_jobs=0,
    )


def run_hourly(iso, frames, locs, load, test_start, score_start, end):
    """Fit both hourly models on days before test_start; predict each lead.

    Returns (test frames by lead, info dict).
    """
    tz = TZ[iso]
    train_wx = grid_weather(frames, locs, 1)
    feat = build_features(train_wx, tz, load)
    is_train = np.array([d < test_start for d in feat["local_date"]])
    train = feat[is_train].dropna(subset=RECENCY_FEATURES + ["load_mw"])
    models = {}
    for name, cols in (("hourly_base", BASE_FEATURES), ("hourly_recency", RECENCY_FEATURES)):
        m = _xgb()
        m.fit(train[cols], train["load_mw"])
        models[name] = (m, cols)

    out = {}
    for lead in TEMP_LEADS:
        other = min((l for l in SCORED_LEADS if l >= lead), default=max(SCORED_LEADS))
        wx = grid_weather(frames, locs, lead, other)
        f = build_features(wx, tz, load)
        f = f[np.array([test_start <= d <= end for d in f["local_date"]])].copy()
        for name, (m, cols) in models.items():
            ok = f[cols].notna().all(axis=1)
            f[name] = np.nan
            if ok.any():
                f.loc[ok, name] = m.predict(f.loc[ok, cols])
        out[lead] = f
    imp = dict(zip(RECENCY_FEATURES, (float(v) for v in models["hourly_recency"][0].feature_importances_)))
    info = {"train_first": str(train.index.min()), "train_last": str(train.index.max()),
            "train_hours": int(len(train)),
            "top_recency_features": [[k, round(v, 3)] for k, v in
                                     sorted(imp.items(), key=lambda kv: -kv[1])[:8]]}
    return out, info


def _iso_daily_model_bits(iso):
    """(wavg function, training file) for the live daily model of one grid."""
    import importlib
    sys.path.insert(0, str(_HERE / "src"))
    if iso == "pjm":
        from temperature_modeling.pjm_load import weighted_avg_temp_f as wavg
    elif iso == "caiso":
        from temperature_modeling.caiso_load import weighted_avg_temp_f_caiso as wavg
    else:
        mod = importlib.import_module("temperature_modeling.%s_load" % iso)
        wavg = getattr(mod, "weighted_avg_temp_f_%s" % iso)
    return wavg, _HERE / "api_cache" / ("%s_load_training.json" % iso)


def run_daily_current(iso, frames, locs, test_start, score_start, end, load=None):
    """Refit the live daily model on days before test_start and replay it.

    Returns ({lead: {target date: MW}}, {date: actual MW}, info) or None.
    """
    wavg, training = _iso_daily_model_bits(iso)
    if not training.exists():
        return None
    from retrain_quantile import _load_observations
    from temperature_modeling.pjm_load import LoadCorrectionModel
    obs = _load_observations(str(training))
    own = {o.date: float(o.actual_load_mw) for o in obs if o.actual_load_mw}
    # The Space's training files stop months before today, so days after their
    # last actual use the hourly source's daily means, scaled to the file's
    # footprint on earlier days, both as truth and as the load the live
    # forecast would have seen.
    actual, ratio, n_ratio = own, None, 0
    if load is not None:
        actual, ratio, n_ratio = extend_actuals(own, daily_truth(load, TZ[iso]), test_start)
    fit_obs = [o for o in obs if o.date < test_start]
    if len(fit_obs) < 200:
        return None
    model = LoadCorrectionModel()
    model.fit(fit_obs)

    tz = TZ[iso]
    # Per location, per lead: {local date: (mean, max, min)} in deg C.
    stats = {}
    for loc in locs:
        f = frames[loc["label"]]
        st = {}
        for lead in TEMP_LEADS:
            st[("t", lead)] = daily_stats_local(f[column("temperature_2m", lead)], tz)
        for lead in SCORED_LEADS:
            st[("dew", lead)] = daily_stats_local(f[column("dew_point_2m", lead)], tz)
            st[("wind", lead)] = daily_stats_local(f[column("wind_speed_10m", lead)], tz)
        stats[loc["label"]] = st

    def other_lead(k):
        return min((l for l in SCORED_LEADS if l >= k), default=max(SCORED_LEADS))

    preds = {lead: {} for lead in TEMP_LEADS}
    issue = test_start - timedelta(days=1)
    while issue + timedelta(days=1) <= end:
        horizon = [issue + timedelta(days=k) for k in TEMP_LEADS]
        recent = []
        for k in range(6, -1, -1):
            d = issue - timedelta(days=k)
            vals = {l["label"]: stats[l["label"]][("t", 1)].get(d, (None,))[0] for l in locs}
            vals = {a: b for a, b in vals.items() if b is not None}
            recent.append(wavg(vals) if vals else None)
        hist = [actual.get(issue - timedelta(days=k)) for k in range(6, -1, -1)]
        if None in recent or None in hist:
            issue += timedelta(days=1)
            continue
        temps, his, los, dews, winds = {}, {}, {}, {}, {}
        ok = True
        for l in locs:
            st = stats[l["label"]]
            row = [st[("t", k)].get(d) for k, d in zip(TEMP_LEADS, horizon)]
            if any(r is None for r in row):
                ok = False
                break
            temps[l["label"]] = [r[0] for r in row]
            his[l["label"]] = [r[1] for r in row]
            los[l["label"]] = [r[2] for r in row]
            dews[l["label"]] = [(st[("dew", other_lead(k))].get(d) or (None, None))[1]
                                for k, d in zip(TEMP_LEADS, horizon)]
            winds[l["label"]] = [(st[("wind", other_lead(k))].get(d) or (None, None))[1]
                                 for k, d in zip(TEMP_LEADS, horizon)]
        if ok:
            try:
                fcs = model.predict_with_uncertainty(
                    forecast_temps_c=temps, forecast_hi_c=his, forecast_lo_c=los,
                    gefs_spread_c={}, forecast_dates=horizon, recent_avg_temps_f=recent,
                    locations=locs, weighted_avg_fn=wavg,
                    forecast_dewpoint_c=dews, forecast_wind_kph=winds,
                    recent_actual_loads_mw=hist)
            except Exception as exc:
                print("    daily model failed at %s: %s" % (issue, exc), flush=True)
                fcs = []
            for fc in fcs:
                k = (fc.valid_date - issue).days
                if k in preds:
                    preds[k][fc.valid_date] = float(fc.mean_load_mw)
        issue += timedelta(days=1)
    info = {"fit_first": str(fit_obs[0].date), "fit_last": str(fit_obs[-1].date),
            "fit_days": len(fit_obs), "own_actuals_last": str(max(own)),
            "extended_with_ratio": None if ratio is None else round(ratio, 4),
            "ratio_days": n_ratio}
    return preds, actual, info


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def apply_level(daily_pred_by_lead, actual, lead, enabled):
    """Scale lead-N daily predictions by the factor known at each issue date."""
    out = {}
    lead1 = daily_pred_by_lead.get(1, {})
    for d, p in daily_pred_by_lead.get(lead, {}).items():
        f = level_factor(lead1, actual, d - timedelta(days=lead)) if enabled else 1.0
        out[d] = p * f
    return out


def score_grid(iso, hourly, daily_cur, official, score_start, end):
    """Every arm on the same days: those where all arms have a prediction and
    an actual. Hourly arms are judged on EIA-930 demand, the daily model on the
    actuals in its own training file."""
    in_score = lambda d: score_start <= d <= end  # noqa: E731
    g = {"daily_mape": {}, "hourly": {}, "level_correction": iso in LEVEL_CORRECTED}
    hourly_arms = ("hourly_base", "hourly_recency")

    # Daily means of the hourly arms, per lead, and EIA local-day actuals.
    daily, actual = {}, {}
    for name in hourly_arms:
        daily[name] = {}
        for lead, f in hourly.items():
            p, a = daily_means(f, name)
            daily[name][lead] = {d: float(v) for d, v in p.items()}
            for d, v in a.items():
                actual.setdefault(name, {})[d] = float(v)
    actual_h = actual.get("hourly_recency", {})
    arms = {n: (daily[n], actual_h) for n in hourly_arms}
    if daily_cur is not None:
        preds, actual_c, info = daily_cur
        g["daily_current_fit"] = info
        arms["daily_current"] = (preds, actual_c)

    for lead in sorted(hourly):
        per_arm = {}
        for name, (pred, act) in arms.items():
            raw = {d: v for d, v in pred.get(lead, {}).items() if in_score(d) and d in act}
            lc = {d: v for d, v in apply_level(pred, act, lead, True).items()
                  if in_score(d) and d in act}
            per_arm[name] = (raw, lc, act)
        common = set.intersection(*[set(r) for r, _, _ in per_arm.values()]) if per_arm else set()
        for name, (raw, _, _) in per_arm.items():
            g.setdefault("days_available", {}).setdefault(name, {})[str(lead)] = len(raw)
        for name, (raw, lc, act) in per_arm.items():
            g["daily_mape"].setdefault(name, {})[str(lead)] = metrics(
                {d: raw[d] for d in common}, act)
            g["daily_mape"].setdefault(name + "_lc", {})[str(lead)] = metrics(
                {d: lc[d] for d in common}, act)

    # Hourly MAPE and daily peak error of the hourly arms, with and without
    # the level factor, on the same hours.
    for lead in SCORED_LEADS:
        f = hourly[lead]
        f = f[np.array([in_score(d) for d in f["local_date"]])]
        ok = f["load_mw"].notna() & f[list(hourly_arms)].notna().all(axis=1)
        f = f[ok].copy()
        for name in hourly_arms:
            fac = {d: level_factor(daily[name][1], actual_h, d - timedelta(days=lead))
                   for d in set(f["local_date"])}
            f[name + "_lc"] = f[name] * f["local_date"].map(fac).astype(float)
            ape = (f[name] - f["load_mw"]).abs() / f["load_mw"]
            ape_lc = (f[name + "_lc"] - f["load_mw"]).abs() / f["load_mw"]
            g["hourly"].setdefault(name, {})[str(lead)] = {
                "n_hours": int(len(f)),
                "hourly_mape": round(float(ape.mean() * 100), 3),
                "hourly_mape_lc": round(float(ape_lc.mean() * 100), 3),
                "peak_mape": daily_peak_mape(f, name),
                "peak_mape_lc": daily_peak_mape(f, name + "_lc"),
            }

    # Operator's own day-ahead forecast (lead 1), on the hours it covers.
    if official is not None and len(official):
        f = hourly[1]
        f = f[np.array([in_score(d) for d in f["local_date"]])].copy()
        f["iso_official"] = official.reindex(f.index)
        ok = f["iso_official"].notna() & f["load_mw"].notna() & f["hourly_recency"].notna()
        if ok.any():
            f = f[ok]
            ape_o = (f["iso_official"] - f["load_mw"]).abs() / f["load_mw"]
            fac = {d: level_factor(daily["hourly_recency"][1], actual_h, d - timedelta(days=1))
                   for d in set(f["local_date"])}
            rec_lc = f["hourly_recency"] * f["local_date"].map(fac).astype(float)
            ape_r = (f["hourly_recency"] - f["load_mw"]).abs() / f["load_mw"]
            ape_r_lc = (rec_lc - f["load_mw"]).abs() / f["load_mw"]
            g["iso_official"] = {
                "n_hours": int(len(f)),
                "hourly_mape": round(float(ape_o.mean() * 100), 3),
                "hourly_recency_same_hours": round(float(ape_r.mean() * 100), 3),
                "hourly_recency_lc_same_hours": round(float(ape_r_lc.mean() * 100), 3),
                "peak_mape": daily_peak_mape(f, "iso_official"),
            }
    return g


def pick(g, arm, lead, lc):
    key = arm + ("_lc" if lc else "")
    m = (g.get("daily_mape", {}).get(key) or {}).get(str(lead))
    return m["mape"] if m else None


def write_report(summary, path):
    L = ["Hourly load models with the recency effect: backtest at real lead times", ""]
    L.append("Score window %s .. %s; trained on days before %s; GFS forecast weather "
             "(Open-Meteo previous runs), %d cities per grid."
             % (summary["score_start"], summary["end"], summary["test_start"],
                summary["locations_per_grid"]))
    for n in summary["notes"]:
        L.append("NOTE: " + n)
    L.append("")
    L.append("Daily-mean MAPE %, as live (level correction on pjm, ercot, miso, nyiso, spp):")
    L.append("  current daily model -> hourly base -> hourly + recency")
    L.append("%-6s %s" % ("grid", "  ".join("d%-22d" % k for k in SCORED_LEADS)))
    for iso, g in summary["grids"].items():
        lc = g.get("level_correction", False)
        cells = []
        for k in SCORED_LEADS:
            c, b, r = (pick(g, "daily_current", k, lc), pick(g, "hourly_base", k, lc),
                       pick(g, "hourly_recency", k, lc))
            cells.append("%s/%s/%s" % tuple("%.2f" % x if x is not None else "-" for x in (c, b, r)))
        n = ((g["daily_mape"].get("hourly_recency") or {}).get("1") or {}).get("n")
        L.append("%-6s %s  days=%s" % (iso, "  ".join("%-23s" % c for c in cells), n))
    L.append("")
    L.append("Hourly MAPE % (and daily peak MAPE %): hourly base -> hourly + recency; operator day-ahead")
    for iso, g in summary["grids"].items():
        h = g.get("hourly", {})
        row = []
        for k in SCORED_LEADS:
            b = (h.get("hourly_base") or {}).get(str(k)) or {}
            r = (h.get("hourly_recency") or {}).get(str(k)) or {}
            lc = g.get("level_correction")
            key, pk = ("hourly_mape_lc", "peak_mape_lc") if lc else ("hourly_mape", "peak_mape")
            row.append("d%d %s->%s (pk %s->%s)" % (k, b.get(key, "-"), r.get(key, "-"),
                                                    b.get(pk, "-"), r.get(pk, "-")))
        off = g.get("iso_official") or {}
        rk = "hourly_recency_lc_same_hours" if g.get("level_correction") else "hourly_recency_same_hours"
        row.append("operator d1 %s vs recency %s on its hours (pk %s)" % (
            off.get("hourly_mape", "-"), off.get(rk, "-"), off.get("peak_mape", "-")))
        L.append("  %-6s %s" % (iso, "; ".join(row)))
    L.append("")
    L.append("Raw (no level correction) daily-mean MAPE %: current -> base -> recency")
    for iso, g in summary["grids"].items():
        cells = []
        for k in SCORED_LEADS:
            c, b, r = (pick(g, "daily_current", k, False), pick(g, "hourly_base", k, False),
                       pick(g, "hourly_recency", k, False))
            cells.append("d%d %s/%s/%s" % ((k,) + tuple("%.2f" % x if x is not None else "-"
                                                         for x in (c, b, r))))
        L.append("  %-6s %s" % (iso, "  ".join(cells)))
    L.append("")
    L.append("Each arm is scored against the series it forecasts (hourly: load_source in summary.json; daily:")
    L.append("its training file's actuals, extended past their last day with the hourly source scaled")
    L.append("to the file's level on days before the test window; daily_current_fit in summary.json).")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iso", action="append", default=None)
    ap.add_argument("--score-days", type=int, default=365)
    ap.add_argument("--train-years", type=float, default=3.0)
    ap.add_argument("--locations-per-grid", type=int, default=6)
    ap.add_argument("--end", help="last scored local day (default: 3 days ago)")
    ap.add_argument("--max-calls", type=int, default=5400)
    ap.add_argument("--per-hour", type=int, default=3000)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--fetch-only", action="store_true",
                    help="fill the weather cache and stop")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = Client(per_hour=args.per_hour, max_calls=args.max_calls)
    all_locs = load_all_locations()

    pr = probe(client, top_locations(all_locs["pjm"], 1)[0])
    print("Probe (share of non-null day-1 hours, one January week):", json.dumps(pr), flush=True)
    if first_full_year(pr) is None:
        raise SystemExit("GFS dew point, wind or cloud missing from the previous-runs archive")
    if args.probe_only:
        return

    end = date.fromisoformat(args.end) if args.end else date.today() - timedelta(days=3)
    train_start, test_start, score_start = windows(end, args.score_days, args.train_years, 2000)
    print("Train %s .. %s; warm-up %s ..; score %s .. %s"
          % (train_start, test_start - timedelta(days=1), test_start, score_start, end), flush=True)

    isos = args.iso or ALL_ISOS
    notes = []
    summary = {"train_start": str(train_start), "test_start": str(test_start),
                          "score_start": str(score_start), "end": str(end),
                          "locations_per_grid": args.locations_per_grid,
                          "weather_model": WEATHER_MODEL, "training_weather": "ERA5 (observed)", "probe": {str(k): v for k, v in pr.items()},
                          "grids": {}, "notes": notes}

    weather = {}
    for iso in isos:
        locs = top_locations(all_locs[iso], args.locations_per_grid)
        print("\n%s: %s" % (iso.upper(), ", ".join(l["label"] for l in locs)), flush=True)
        try:
            weather[iso] = (locs, fetch_grid_weather(client, iso, locs, train_start, test_start, end))
        except BudgetExhausted as exc:
            notes.append("Weather fetch stopped during %s (%s); rerun to resume from the cache"
                         % (iso, str(exc)[:120]))
            print(notes[-1], flush=True)
            break
    summary["weighted_calls_used_this_run"] = round(client.used)
    if args.fetch_only:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    for iso, (locs, frames) in weather.items():
        print("\n%s: models" % iso.upper(), flush=True)
        try:
            load, official = eia_load(iso, train_start - timedelta(days=5), end + timedelta(days=1))
        except Exception as exc:
            notes.append("%s skipped: %s" % (iso, str(exc)[:200]))
            print(notes[-1], flush=True)
            continue
        print("  EIA demand %d h, operator forecast %d h" % (len(load), len(official)), flush=True)
        pre = load[load.index < pd.Timestamp(test_start, tz="UTC")]
        if pre.notna().sum() < 8760:
            notes.append("%s skipped: only %d hours of load before %s to train on (%s)"
                         % (iso, pre.notna().sum(), test_start, LOAD_SOURCE.get(iso)))
            print(notes[-1], flush=True)
            continue
        hourly, info = run_hourly(iso, frames, locs, load, test_start, score_start, end)
        info["load_peak_local_hour"] = peak_hours(pre, TZ[iso])
        print("  hourly models trained on %d h; load peaks at local hour %s"
              % (info["train_hours"], info["load_peak_local_hour"]), flush=True)
        try:
            daily_cur = run_daily_current(iso, frames, locs, test_start, score_start, end, load)
        except Exception as exc:  # keep the hourly results if the replay breaks
            notes.append("%s: daily model replay failed: %s" % (iso, exc))
            daily_cur = None
        g = score_grid(iso, hourly, daily_cur, official, score_start, end)
        g["hourly_fit"] = info
        g["cities"] = [l["label"] for l in locs]
        summary["grids"][iso] = g
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                              encoding="utf-8")

    summary["load_source"] = dict(LOAD_SOURCE)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                          encoding="utf-8")
    write_report(summary, out_dir / "report.txt")
    print((out_dir / "report.txt").read_text(encoding="utf-8"))
    return summary


if __name__ == "__main__":
    main()
