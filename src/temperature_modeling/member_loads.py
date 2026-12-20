"""
Load forecasts averaged over weather ensemble members.

The live forecast feeds the load model one set of temperatures per day.
Averaging the weather first and then running the load model is not the same
as running the load model on each possible weather outcome and averaging the
loads: load rises faster in a cold snap than it falls in a mild spell, so the
averaged temperatures understate the expected load whenever the members
disagree. The days 8 to 15 diagnosis (PR 2) found PJM's coldest third of days
about 12.7 GW low at day 15 with the GEFS ensemble mean, partly for this
reason.

This module runs the load model once per member of each ensemble saved by
archive_ensemble_members.py (ECMWF IFS and AIFS, Google WeatherNext 2, NOAA's
AI ensemble and the GFS ensemble), each member through the same
predict_with_uncertainty as the live forecast, so each member keeps its own
day-to-day load lags. Each ensemble's member loads are averaged, then the
ensembles are averaged with equal weight, so WeatherNext 2's 64 members don't
outvote the 31-member ensembles.

The same members are also averaged into one set of temperatures and run once
("mean weather"). The difference between the two is the part of the load
that averaging the weather loses, and it is what the live cache shows as an
adjustment to the headline forecast. Working with the difference keeps the
headline's own weather (the GFS-led blend) and cancels the small bias from
the archive's three-hourly readings, whose daily highs and lows are a little
less extreme than the hourly ones the models were trained on.

Weather days are UTC days, as in the training data.

MEMBER_LOAD_AVERAGE=0 turns it off in the forecast refresh.
"""

from __future__ import annotations

import logging
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

log = logging.getLogger(__name__)

REPO = "JolllyAkshay/temperature-modeling"
MODEL_KEYS = ("ecmwf_ifs", "ecmwf_aifs", "weathernext2", "noaa_aigefs", "gfs_ens")
STEP_HOURS = 3
SAMPLES_PER_DAY = 24 // STEP_HOURS

# Wall-clock allowance per ISO in the forecast refresh. Ensembles not reached
# in time are left out (and listed as skipped) rather than slowing the refresh.
DEFAULT_BUDGET_S = 120.0

INPUT_KEYS = ("avg_c", "hi_c", "lo_c", "apparent_hi_c", "dewpoint_c", "wind_kph")


def enabled() -> bool:
    return os.environ.get("MEMBER_LOAD_AVERAGE", "1") != "0"


def budget_seconds() -> float:
    try:
        return float(os.environ.get("MEMBER_LOAD_BUDGET_S", DEFAULT_BUDGET_S))
    except ValueError:
        return DEFAULT_BUDGET_S


# ---------------------------------------------------------------------------
# Weather: three-hourly member readings -> daily model inputs
# ---------------------------------------------------------------------------

def apparent_temp_c(t_c: float, td_c: float, wind_ms: float) -> float:
    """Apparent temperature (Australian BoM formula, no radiation term), the
    one Open-Meteo's apparent_temperature uses: Ta + 0.33 e - 0.70 ws - 4.00,
    with e the vapour pressure in hPa from the dew point."""
    e = 6.105 * math.exp(17.27 * td_c / (237.7 + td_c))
    return t_c + 0.33 * e - 0.70 * wind_ms - 4.0


def daily_member_inputs(df, iso: str, dates: List[date]) -> Dict[int, dict]:
    """
    One ensemble's archived rows -> per-member daily inputs for the load model.

    df: the archive's long-format frame (iso, location, time, member,
        temperature_2m, dew_point_2m, wind_speed_10m in m/s).
    Returns {member: {"avg_c"|"hi_c"|"lo_c"|"apparent_hi_c"|"dewpoint_c"|
             "wind_kph": {location label: [value or None per date]}}},
    the same shape precache_forecasts passes to predict_with_uncertainty.
    A day is used only when all eight three-hourly readings are present.
    """
    import numpy as np

    sub = df[df["iso"].astype(str) == iso]
    if sub.empty:
        return {}
    sub = sub.dropna(subset=["temperature_2m"]).copy()
    sub["day"] = sub["time"].dt.tz_convert("UTC").dt.date
    sub = sub[sub["day"].isin(set(dates))]
    if sub.empty:
        return {}
    t = sub["temperature_2m"].astype(float)
    td = sub["dew_point_2m"].astype(float)
    ws = sub["wind_speed_10m"].astype(float)
    e = 6.105 * np.exp(17.27 * td / (237.7 + td))
    sub["app"] = t + 0.33 * e - 0.70 * ws - 4.0
    sub["loc"] = sub["location"].astype(str)
    g = sub.groupby(["member", "loc", "day"], observed=True)
    agg = g.agg(n=("temperature_2m", "size"), hi=("temperature_2m", "max"),
                lo=("temperature_2m", "min"), app=("app", "max"),
                dew=("dew_point_2m", "max"), wind=("wind_speed_10m", "max"))
    agg = agg[agg["n"] >= SAMPLES_PER_DAY]

    idx = {d: i for i, d in enumerate(dates)}
    out: Dict[int, dict] = {}
    for (member, loc, day), row in agg.iterrows():
        m = out.setdefault(int(member), {k: {} for k in INPUT_KEYS})
        i = idx[day]

        def put(key, value):
            m[key].setdefault(loc, [None] * len(dates))[i] = (
                None if value is None or (isinstance(value, float) and math.isnan(value))
                else float(value))

        hi, lo = float(row["hi"]), float(row["lo"])
        put("hi_c", hi)
        put("lo_c", lo)
        put("avg_c", (hi + lo) / 2)  # as the live forecast does
        put("apparent_hi_c", row["app"])
        put("dewpoint_c", row["dew"])
        put("wind_kph", None if math.isnan(row["wind"]) else float(row["wind"]) * 3.6)
    return out


def mean_inputs(by_member: Dict[int, dict]) -> dict:
    """Average the members' daily inputs, location by location and day by day."""
    out = {k: {} for k in INPUT_KEYS}
    for key in INPUT_KEYS:
        labels = {lab for m in by_member.values() for lab in m[key]}
        for lab in labels:
            series = [m[key][lab] for m in by_member.values() if lab in m[key]]
            n = max(len(s) for s in series)
            vals = []
            for i in range(n):
                xs = [s[i] for s in series if i < len(s) and s[i] is not None]
                vals.append(sum(xs) / len(xs) if xs else None)
            out[key][lab] = vals
    return out


# ---------------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------------

def run_inputs(model, inputs: dict, dates: List[date], locations: list,
               weighted_avg_fn: Callable, recent_avg_temps_f=None,
               recent_actual_loads_mw=None) -> List[Optional[float]]:
    """Mean load (MW) per date for one set of daily inputs, or None where the
    inputs have a gap."""
    fc = model.predict_with_uncertainty(
        forecast_temps_c=inputs["avg_c"], forecast_hi_c=inputs["hi_c"],
        forecast_lo_c=inputs["lo_c"], gefs_spread_c={}, forecast_dates=dates,
        recent_avg_temps_f=recent_avg_temps_f, locations=locations,
        weighted_avg_fn=weighted_avg_fn,
        forecast_apparent_hi_c=inputs.get("apparent_hi_c") or None,
        forecast_dewpoint_c=inputs.get("dewpoint_c") or None,
        forecast_wind_kph=inputs.get("wind_kph") or None,
        recent_actual_loads_mw=recent_actual_loads_mw,
    )
    by_date = {lf.valid_date: lf.mean_load_mw for lf in fc}
    return [by_date.get(d) for d in dates]


def _complete_days(inputs: dict, locations: list, n: int) -> List[bool]:
    """A day counts only when every location has a temperature for it, so a
    member missing a city doesn't shift the regional weighting."""
    labels = [loc["label"] for loc in locations]
    ok = []
    for i in range(n):
        ok.append(all((inputs["avg_c"].get(lab) or [None] * n)[i] is not None for lab in labels))
    return ok


def ensemble_loads(model, by_member: Dict[int, dict], dates: List[date], locations: list,
                   weighted_avg_fn: Callable, recent_avg_temps_f=None,
                   recent_actual_loads_mw=None, deadline: Optional[float] = None) -> dict:
    """
    One ensemble: load from each member, their average, and load from the
    members' averaged weather.

    Returns {"members": n, "member_mw": {member: [..]}, "member_avg_mw": [..],
             "mean_weather_mw": [..], "control_mw": [..], "complete": bool}.
    complete is False when the deadline cut the member loop short; the
    average then covers the members done so far.
    """
    n = len(dates)
    kw = dict(locations=locations, weighted_avg_fn=weighted_avg_fn,
              recent_avg_temps_f=recent_avg_temps_f,
              recent_actual_loads_mw=recent_actual_loads_mw)
    member_mw: Dict[int, List[Optional[float]]] = {}
    complete = True
    for member in sorted(by_member):
        if deadline is not None and time.time() > deadline:
            complete = False
            break
        inputs = by_member[member]
        ok = _complete_days(inputs, locations, n)
        loads = run_inputs(model, inputs, dates, **kw)
        member_mw[member] = [v if good else None for v, good in zip(loads, ok)]

    def avg(vals):
        xs = [v for v in vals if v is not None]
        return sum(xs) / len(xs) if xs else None

    member_avg = [avg([m[i] for m in member_mw.values()]) for i in range(n)]
    mean_in = mean_inputs({k: by_member[k] for k in member_mw})
    mean_ok = _complete_days(mean_in, locations, n)
    mean_weather = run_inputs(model, mean_in, dates, **kw) if member_mw else [None] * n
    mean_weather = [v if good else None for v, good in zip(mean_weather, mean_ok)]
    control = member_mw.get(0, [None] * n)
    return {"members": len(member_mw), "member_mw": member_mw,
            "member_avg_mw": member_avg, "mean_weather_mw": mean_weather,
            "control_mw": control, "complete": complete}


def pool(per_model: Dict[str, dict], key: str, n: int) -> List[Optional[float]]:
    """Equal-weight average across ensembles of one series (member_avg_mw,
    mean_weather_mw or control_mw), day by day, over the ensembles that have
    a value that day. A day is pooled only when the same ensembles have both
    the member average and the mean-weather load, so the two stay comparable."""
    out = []
    for i in range(n):
        xs = [r[key][i] for r in per_model.values()
              if r["member_avg_mw"][i] is not None and r["mean_weather_mw"][i] is not None]
        out.append(sum(xs) / len(xs) if xs else None)
    return out


def member_spread(per_model: Dict[str, dict], n: int, q: float) -> List[Optional[float]]:
    """Quantile q of all members' loads across every ensemble, day by day."""
    out = []
    for i in range(n):
        xs = sorted(v[i] for r in per_model.values() for v in r["member_mw"].values()
                    if v[i] is not None)
        if not xs:
            out.append(None)
            continue
        pos = q * (len(xs) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        out.append(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))
    return out


# ---------------------------------------------------------------------------
# Archive files
# ---------------------------------------------------------------------------

def archive_url(day: date, key: str) -> str:
    return ("https://github.com/%s/releases/download/ensemble-archive-%s/ens_%s_%s.parquet"
            % (REPO, day.strftime("%Y-%m"), day.strftime("%Y%m%d"), key))


def fetch_archive_day(day: date, cache_dir: Path, session, keys: Iterable[str] = MODEL_KEYS,
                      timeout: float = 60.0) -> Dict[str, Path]:
    """Download (once) the archived member files for one day. Missing files
    are skipped. Returns {model key: local path}."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for key in keys:
        path = cache_dir / ("ens_%s_%s.parquet" % (day.strftime("%Y%m%d"), key))
        if not path.exists():
            try:
                r = session.get(archive_url(day, key), timeout=timeout)
                if r.status_code != 200:
                    continue
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(path)
            except Exception as exc:  # noqa: BLE001 - a missing day is normal
                log.info("member archive %s %s not fetched: %s", day, key, exc)
                continue
        out[key] = path
    return out


def latest_archive(cache_dir: Path, session, today: Optional[date] = None,
                   max_back: int = 2) -> tuple:
    """(archive day, {model key: path}) for the newest day with any files,
    trying today (UTC) and up to max_back days before it."""
    today = today or datetime.now(timezone.utc).date()
    for k in range(max_back + 1):
        day = today - timedelta(days=k)
        files = fetch_archive_day(day, cache_dir, session)
        if files:
            return day, files
    return None, {}


_FRAMES: Dict[Path, object] = {}


def read_frame(path: Path):
    """Read an archive file once per process (every ISO is in each file)."""
    if path not in _FRAMES:
        import pandas as pd
        _FRAMES[path] = pd.read_parquet(
            path, columns=["iso", "location", "time", "member", "temperature_2m",
                           "dew_point_2m", "wind_speed_10m"])
    return _FRAMES[path]


# ---------------------------------------------------------------------------
# The live forecast's shadow series
# ---------------------------------------------------------------------------

def shadow_forecast(iso: str, model, dates: List[date], headline_mw: Dict[date, float],
                    locations: list, weighted_avg_fn: Callable, cache_dir: Path, session,
                    recent_avg_temps_f=None, recent_actual_loads_mw=None,
                    level_factor: float = 1.0, budget_s: Optional[float] = None) -> Optional[dict]:
    """
    Member-averaged load for the live forecast's dates, for the cache.

    It does not change the headline forecast. Returns None when no archive
    file is available. Values are GW; None where a day isn't covered (the
    archive is saved once a day, so refreshes before that day's save use the
    previous day's file and miss the last forecast day).
    """
    started = time.time()
    deadline = started + (budget_seconds() if budget_s is None else budget_s)
    archive_day, files = latest_archive(cache_dir, session)
    if not files:
        return None
    n = len(dates)
    per_model: Dict[str, dict] = {}
    skipped = []
    for key in MODEL_KEYS:
        if key not in files:
            continue
        if time.time() > deadline:
            skipped.append(key)
            continue
        by_member = daily_member_inputs(read_frame(files[key]), iso, dates)
        if not by_member:
            continue
        res = ensemble_loads(model, by_member, dates, locations, weighted_avg_fn,
                             recent_avg_temps_f, recent_actual_loads_mw, deadline)
        if res["members"]:
            per_model[key] = res
        if not res["complete"]:
            skipped.append(key + " (partial)")
    if not per_model:
        return None

    f = level_factor or 1.0

    def gw(vals):
        return [round(v * f / 1000, 2) if v is not None else None for v in vals]

    member_avg = pool(per_model, "member_avg_mw", n)
    mean_weather = pool(per_model, "mean_weather_mw", n)
    adjusted = []
    for d, b, a in zip(dates, member_avg, mean_weather):
        h = headline_mw.get(d)
        adjusted.append(round((h + (b - a) * f) / 1000, 2)
                        if h is not None and b is not None and a is not None else None)
    return {
        "archive_day": archive_day.isoformat(),
        "dates": [d.isoformat() for d in dates],
        "models": {k: r["members"] for k, r in per_model.items()},
        "skipped": skipped,
        "member_avg_gw": gw(member_avg),
        "mean_weather_gw": gw(mean_weather),
        "adjusted_gw": adjusted,
        "member_p10_gw": gw(member_spread(per_model, n, 0.1)),
        "member_p90_gw": gw(member_spread(per_model, n, 0.9)),
        "level_factor": f,
        "seconds": round(time.time() - started, 1),
    }
