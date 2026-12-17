"""
Collect ERCOT hourly load, wind and solar history for the hourly pilot.

The production models are daily. Storage dispatch, scarcity pricing and
flexible loads all key off the peak hour and the evening net-load ramp, so the
first hourly model needs an hourly history of demand and of the wind and solar
that net it down.

Source: EIA Form EIA-930 through the EIA v2 API, which ERCOT (respondent ERCO)
reports to hourly in UTC:
  - demand              electricity/rto/region-data      type=D
  - wind, solar output  electricity/rto/fuel-type-data   fueltype=WND, SUN

Output: api_cache/ercot_hourly.csv with one row per UTC hour
    utc_hour, load_mw, wind_mw, solar_mw, net_load_mw
where net_load_mw = load - wind - solar, written only for hours where all three
are present. A short summary (coverage, peaks, largest 3-hour net-load ramp)
is printed so gaps show up before any modelling.

Usage:
    export EIA_API_KEY=...       # free key from eia.gov; DEMO_KEY is rate-limited
    python collect_ercot_hourly.py --years 5
    python collect_ercot_hourly.py --start 2021-12-01 --end 2026-11-30 --out ercot.csv
"""

import argparse
import csv
import json
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

_HERE = Path(__file__).parent
_BASE = "https://api.eia.gov/v2/electricity/rto/"
_CACHE_DIR = _HERE / "api_cache" / "ercot_hourly_raw"
RESPONDENT = "ERCO"


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def to_series(rows, key_field=None, key_value=None):
    """EIA rows -> {utc_hour: mw}, optionally filtered on one facet."""
    out = {}
    for r in rows:
        if key_field and r.get(key_field) != key_value:
            continue
        p, v = r.get("period"), r.get("value")
        if not p or v is None:
            continue
        try:
            out[p] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def merge_hourly(load, wind, solar):
    """Join the three series on UTC hour; net load only where all three exist.

    Solar is reported as missing rather than 0 at night by some BAs, so a
    missing solar hour with load and wind present is treated as 0 only when the
    other solar hours of that UTC day exist (i.e. the series is live that day).
    """
    solar_days = {p[:10] for p in solar}
    rows = []
    for hour in sorted(load):
        l = load[hour]
        w = wind.get(hour)
        s = solar.get(hour)
        if s is None and hour[:10] in solar_days:
            s = 0.0
        net = l - w - s if (w is not None and s is not None) else None
        rows.append({"utc_hour": hour, "load_mw": l, "wind_mw": w,
                     "solar_mw": s, "net_load_mw": net})
    return rows


def max_ramp(rows, hours=3, field="net_load_mw"):
    """Largest rise in field over `hours` consecutive hours -> (rise_mw, end_hour)."""
    def _dt(h):
        return datetime.strptime(h, "%Y-%m-%dT%H")
    by_hour = {_dt(r["utc_hour"]): r[field] for r in rows if r[field] is not None}
    best = (None, None)
    for t, v in by_hour.items():
        prev = by_hour.get(t - timedelta(hours=hours))
        if prev is None:
            continue
        rise = v - prev
        if best[0] is None or rise > best[0]:
            best = (rise, t.strftime("%Y-%m-%dT%H"))
    return best


def summarize(rows):
    n = len(rows)
    full = [r for r in rows if r["net_load_mw"] is not None]
    if not full:
        return {"hours": n, "complete_hours": 0}
    peak = max(full, key=lambda r: r["load_mw"])
    npeak = max(full, key=lambda r: r["net_load_mw"])
    ramp, ramp_end = max_ramp(full)
    return {
        "hours": n,
        "complete_hours": len(full),
        "first": full[0]["utc_hour"],
        "last": full[-1]["utc_hour"],
        "peak_load_mw": peak["load_mw"], "peak_load_hour": peak["utc_hour"],
        "peak_net_load_mw": npeak["net_load_mw"], "peak_net_load_hour": npeak["utc_hour"],
        "max_3h_net_ramp_mw": ramp, "max_3h_net_ramp_end": ramp_end,
    }


def month_chunks(start, end, months=1):
    """Split [start, end] into pieces of whole calendar months.

    EIA answers slowly per request, so fewer, larger requests finish sooner.
    Three months of hourly wind plus solar is about 4,400 rows, under EIA's
    5,000-row page, so each chunk is still one request per route.
    """
    cur = start
    while cur <= end:
        nxt = cur.replace(day=1)
        for _ in range(months):
            nxt = (nxt + timedelta(days=32)).replace(day=1)
        yield cur, min(end, nxt - timedelta(days=1))
        cur = nxt


# ---------------------------------------------------------------------------
# EIA fetch (network)
# ---------------------------------------------------------------------------

def _get_with_retries(session, url, params, attempts=6):
    """GET that rides out EIA's slow responses, dropped connections and 5xx.

    A read timeout used to end the whole multi-year pull partway through.
    """
    last = None
    for attempt in range(attempts):
        try:
            r = session.get(url, params=params, timeout=(15, 120))
        except requests.RequestException as exc:
            last = "%s" % type(exc).__name__
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            last = "HTTP %d" % r.status_code
            time.sleep(10 * (attempt + 1))
            continue
        raise SystemExit("EIA HTTP %d: %s" % (r.status_code, r.text[:200]))
    raise SystemExit("EIA: gave up after %d tries (last: %s)" % (attempts, last))


def _fetch(route, facets, start, end, session, api_key, refresh):
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_".join("%s-%s" % (k, "+".join(v)) for k, v in sorted(facets.items()))
    cache = _CACHE_DIR / ("%s_%s_%s_%s.json" % (route.replace("/", "-"), tag, start, end))
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    rows, offset = [], 0
    while True:
        params = {
            "api_key": api_key, "frequency": "hourly", "data[0]": "value",
            "start": start.strftime("%Y-%m-%dT00"), "end": end.strftime("%Y-%m-%dT23"),
            "length": 5000, "offset": offset,
            "sort[0][column]": "period", "sort[0][direction]": "asc",
        }
        for k, v in facets.items():
            params["facets[%s][]" % k] = v
        r = _get_with_retries(session, _BASE + route + "/data/", params)
        resp = r.json().get("response", {})
        batch = resp.get("data", [])
        rows.extend(batch)
        offset += len(batch)
        if not batch or offset >= int(resp.get("total", 0)):
            break
    cache.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def collect(start, end, session, api_key, refresh=False):
    load, wind, solar = {}, {}, {}
    for s, e in month_chunks(start, end, months=3):
        d = _fetch("region-data", {"respondent": [RESPONDENT], "type": ["D"]},
                   s, e, session, api_key, refresh)
        f = _fetch("fuel-type-data", {"respondent": [RESPONDENT], "fueltype": ["WND", "SUN"]},
                   s, e, session, api_key, refresh)
        load.update(to_series(d))
        wind.update(to_series(f, "fueltype", "WND"))
        solar.update(to_series(f, "fueltype", "SUN"))
        print("  %s .. %s  load %d h, wind %d h, solar %d h"
              % (s, e, len(load), len(wind), len(solar)), flush=True)
    return merge_hourly(load, wind, solar)


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["utc_hour", "load_mw", "wind_mw", "solar_mw", "net_load_mw"])
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--out", default=str(_HERE / "api_cache" / "ercot_hourly.csv"))
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)

    end = date.fromisoformat(args.end) if args.end else date.today() - timedelta(days=2)
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=365 * args.years)

    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})
    rows = collect(start, end, session, os.environ.get("EIA_API_KEY", "DEMO_KEY"), args.refresh)
    write_csv(rows, args.out)
    summary = summarize(rows)
    print("\nWrote %s" % args.out)
    for k, v in summary.items():
        print("  %-22s %s" % (k, v))
    return summary


if __name__ == "__main__":
    main()
