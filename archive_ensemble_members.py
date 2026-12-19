"""
Save every member of the free ensemble weather forecasts, once a day.

Open-Meteo serves the individual members of each ensemble (ECMWF IFS, ECMWF
AIFS, GFS ensemble, NOAA's AI ensemble, Google WeatherNext 2) for only about
three days. Long-lead load forecasts are better made by running the load
model on each member and averaging the loads, but that can only be
backtested on member forecasts saved at the time. This script saves them.

For each grid operator (ISO) it requests the same weighted cities the load
models use, for each model, and writes one Parquet file per model:

    ensemble_archive/<YYYY-MM-DD>/ens_<YYYYMMDD>_<model>.parquet
    ensemble_archive/<YYYY-MM-DD>/manifest.json

Rows are long format: iso, location, weight, time (UTC), member (0 is the
control run), then one column per weather variable. Values are kept every
--step-hours hours (3 by default, the native step of most of these models)
to keep files small.

Usage
    python archive_ensemble_members.py --out ensemble_archive
    python archive_ensemble_members.py --models ecmwf_ifs --isos pjm --out /tmp/x
"""

import argparse
import ast
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import requests

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"

ISOS = ["pjm", "caiso", "ercot", "miso", "nyiso", "isone", "spp"]

# Open-Meteo model ids. Several candidates are listed where the id was not
# confirmed when this was written; the first that returns members is used,
# and the manifest records which one.
MODELS = {
    "ecmwf_ifs": ["ecmwf_ifs025"],
    "ecmwf_aifs": ["ecmwf_aifs025"],
    "weathernext2": ["google_weathernext2_ensemble"],
    "noaa_aigefs": ["ncep_aigefs025"],
    "gfs_ens": ["gfs025"],
}

VARIABLES = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "cloud_cover",
             "shortwave_radiation"]

_MEMBER_RE = re.compile(r"^(?P<var>.+?)_member(?P<num>\d+)$")


def load_locations(repo_root):
    """Read <ISO>_LOAD_LOCATIONS from src/temperature_modeling/<iso>.py without importing it."""
    out = {}
    for iso in ISOS:
        path = os.path.join(repo_root, "src", "temperature_modeling", f"{iso}.py")
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        name = f"{iso.upper()}_LOAD_LOCATIONS"
        for node in tree.body:
            targets = []
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                value = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                targets = [node.target.id]
                value = node.value
            if name in targets:
                locs = ast.literal_eval(value)
                out[iso] = [{"label": l["label"], "lat": float(l["lat"]),
                             "lon": float(l["lon"]), "weight": float(l.get("weight", 1.0))}
                            for l in locs]
                break
        if iso not in out:
            raise ValueError(f"{name} not found in {path}")
    return out


def split_member_key(key):
    """'temperature_2m_member07' -> ('temperature_2m', 7); 'temperature_2m' -> ('temperature_2m', 0)."""
    m = _MEMBER_RE.match(key)
    if m:
        return m.group("var"), int(m.group("num"))
    return key, 0


def parse_location(obj, iso, loc, step_hours=3, variables=VARIABLES):
    """Turn one location's ensemble response into long-format row dicts."""
    hourly = obj.get("hourly") or {}
    times = hourly.get("time") or []
    keep = [i for i, t in enumerate(times) if int(t[11:13]) % step_hours == 0]
    by_member = {}
    for key, values in hourly.items():
        if key == "time" or not isinstance(values, list):
            continue
        var, member = split_member_key(key)
        if var not in variables:
            continue
        by_member.setdefault(member, {})[var] = values
    rows = []
    for member, series in sorted(by_member.items()):
        for i in keep:
            row = {"iso": iso, "location": loc["label"], "weight": loc["weight"],
                   "time": times[i], "member": member}
            any_value = False
            for var in variables:
                vals = series.get(var)
                v = vals[i] if vals is not None and i < len(vals) else None
                row[var] = None if v is None else round(float(v), 1)
                any_value = any_value or v is not None
            if any_value:
                rows.append(row)
    return rows


def count_members(rows):
    return len({r["member"] for r in rows})


class QuotaExhausted(RuntimeError):
    """Open-Meteo's daily request allowance is used up; stop asking today."""


# Open-Meteo's free tier limits weighted requests per minute, hour and day, and
# member forecasts weigh a lot. A minute limit is waited out; an hour limit is
# waited out once (the job has time); a day limit stops the run.
_HOUR_WAITS = {"left": 1}


def _seconds_to_next_hour():
    now = datetime.now(timezone.utc)
    return 3600 - (now.minute * 60 + now.second) + 60


def get_with_retry(session, params, tries=4, pause=5.0):
    """GET the ensemble API, waiting out rate limits and retrying server errors."""
    last = None
    for attempt in range(tries):
        t0 = time.time()
        try:
            r = session.get(ENSEMBLE_URL, params=params, timeout=60)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
            print(f"    {params.get('models')}: {type(exc).__name__} after "
                  f"{time.time() - t0:.0f}s (try {attempt + 1})", flush=True)
            time.sleep(pause * (2 ** attempt))
            continue
        print(f"    {params.get('models')}: HTTP {r.status_code} in {time.time() - t0:.1f}s "
              f"(try {attempt + 1})", flush=True)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 400:
            # Bad request (for example an unknown model id): not worth retrying.
            raise ValueError(f"HTTP 400: {r.text[:200]}")
        last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code == 429:
            reason = r.text.lower()
            if "daily" in reason:
                raise QuotaExhausted(r.text[:200])
            if "hourly" in reason:
                if _HOUR_WAITS["left"] <= 0:
                    raise QuotaExhausted(r.text[:200])
                _HOUR_WAITS["left"] -= 1
                wait = _seconds_to_next_hour()
                print(f"    hourly limit reached; waiting {wait}s for the next hour", flush=True)
                time.sleep(wait)
                continue
            time.sleep(65)  # minutely limit
            continue
        if r.status_code not in (500, 502, 503, 504):
            raise last
        time.sleep(pause * (2 ** attempt))
    raise last


def fetch_iso_model(session, model_id, locs, iso, forecast_days, step_hours, run=None):
    params = {
        "latitude": ",".join(f"{l['lat']:.4f}" for l in locs),
        "longitude": ",".join(f"{l['lon']:.4f}" for l in locs),
        "hourly": ",".join(VARIABLES),
        "models": model_id,
        "forecast_days": forecast_days,
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    if run:
        params["run"] = run
    data = get_with_retry(session, params)
    objs = data if isinstance(data, list) else [data]
    if len(objs) != len(locs):
        raise ValueError(f"expected {len(locs)} locations, got {len(objs)}")
    rows = []
    for obj, loc in zip(objs, locs):
        rows.extend(parse_location(obj, iso, loc, step_hours))
    return rows


def archive_model(session, key, candidates, locations, isos, forecast_days, step_hours,
                  run, pause, budget_s=600.0):
    """Fetch one model for all ISOs within budget_s seconds. Returns (rows, info dict)."""
    started = time.time()
    info = {"model": key, "model_id": None, "run_requested": run, "run_used": None,
            "isos": {}, "errors": []}
    model_id = None
    run_used = None
    # Find a working id (and whether the API takes the run parameter) on the first ISO.
    first = isos[0]
    for cand in candidates:
        if time.time() - started > budget_s:
            info["errors"].append(f"{cand}: not tried, {key} passed its {budget_s:.0f}s budget")
            break
        for r in ([run, None] if run else [None]):
            try:
                rows = fetch_iso_model(session, cand, locations[first], first,
                                       forecast_days, step_hours, run=r)
            except QuotaExhausted:
                raise
            except Exception as exc:  # noqa: BLE001 - record and try the next option
                info["errors"].append(f"{cand} run={r}: {exc}"[:300])
                time.sleep(pause)
                continue
            if count_members(rows) >= 2:
                model_id, run_used = cand, r
                break
            info["errors"].append(f"{cand} run={r}: only {count_members(rows)} member(s)")
        if model_id:
            break
    if not model_id:
        return [], info
    info["model_id"] = model_id
    info["run_used"] = run_used or "latest"
    all_rows = list(rows)
    info["isos"][first] = {"members": count_members(rows), "rows": len(rows)}
    for iso in isos[1:]:
        if time.time() - started > budget_s:
            info["errors"].append(f"{iso}: skipped, {key} passed its {budget_s:.0f}s budget")
            continue
        time.sleep(pause)
        try:
            rows = fetch_iso_model(session, model_id, locations[iso], iso,
                                   forecast_days, step_hours, run=run_used)
        except QuotaExhausted as exc:
            info["errors"].append(f"{iso}: stopped, daily request allowance used up")
            info["quota_exhausted"] = True
            break
        except Exception as exc:  # noqa: BLE001
            info["errors"].append(f"{iso}: {exc}"[:300])
            continue
        all_rows.extend(rows)
        info["isos"][iso] = {"members": count_members(rows), "rows": len(rows)}
    info["seconds"] = round(time.time() - started)
    return all_rows, info


def write_parquet(rows, path):
    import pandas as pd
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["iso"] = df["iso"].astype("category")
    df["location"] = df["location"].astype("category")
    df["member"] = df["member"].astype("int16")
    for var in VARIABLES:
        if var in df:
            df[var] = df[var].astype("float32")
    df.to_parquet(path, index=False, compression="zstd")
    return len(df)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="ensemble_archive")
    ap.add_argument("--models", default=",".join(MODELS), help="comma list of model keys")
    ap.add_argument("--isos", default=",".join(ISOS))
    ap.add_argument("--forecast-days", type=int, default=15)
    ap.add_argument("--step-hours", type=int, default=3)
    ap.add_argument("--run-hour", type=int, default=-1,
                    help="UTC hour of today's run to ask for first (default: latest run only)")
    ap.add_argument("--model-budget", type=float, default=4800.0,
                    help="seconds allowed per model before remaining grids are skipped")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between requests")
    args = ap.parse_args(argv)

    repo_root = os.path.dirname(os.path.abspath(__file__))
    locations = load_locations(repo_root)
    isos = [i.strip() for i in args.isos.split(",") if i.strip()]
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    now = datetime.now(timezone.utc)
    run = (now.strftime("%Y-%m-%d") + f"T{args.run_hour:02d}:00") if args.run_hour >= 0 else None
    day_dir = os.path.join(args.out, now.strftime("%Y-%m-%d"))
    os.makedirs(day_dir, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = "temperature-modeling-ensemble-archive"
    manifest = {"fetched_at": now.isoformat(timespec="seconds"), "variables": VARIABLES,
                "step_hours": args.step_hours, "forecast_days": args.forecast_days,
                "models": []}
    saved = 0
    quota_gone = False
    for key in keys:
        print(f"{key}: fetching", flush=True)
        if quota_gone:
            manifest["models"].append({"model": key, "errors": ["not tried: daily allowance used up"]})
            continue
        try:
            rows, info = archive_model(session, key, MODELS[key], locations, isos,
                                       args.forecast_days, args.step_hours, run, args.pause,
                                       args.model_budget)
        except QuotaExhausted:
            rows, info = [], {"model": key, "errors": ["daily request allowance used up"],
                              "quota_exhausted": True}
        quota_gone = quota_gone or bool(info.get("quota_exhausted"))
        if rows:
            path = os.path.join(day_dir, f"ens_{now:%Y%m%d}_{key}.parquet")
            info["file"] = os.path.basename(path)
            info["rows"] = write_parquet(rows, path)
            info["bytes"] = os.path.getsize(path)
            saved += 1
            print(f"{key}: id={info['model_id']} run={info['run_used']} rows={info['rows']} "
                  f"bytes={info['bytes']} isos={len(info['isos'])}", flush=True)
        else:
            print(f"::warning::{key}: no members saved ({'; '.join(info['errors'][-3:])})",
                  flush=True)
        for err in info["errors"]:
            print(f"  {key} note: {err}", flush=True)
        manifest["models"].append(info)
        time.sleep(args.pause)

    with open(os.path.join(day_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Saved {saved} of {len(keys)} models to {day_dir}", flush=True)
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
