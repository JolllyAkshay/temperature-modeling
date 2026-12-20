"""
Where, and under which id, does Open-Meteo serve Google's WeatherNext 2?

The forecast API rejects ``google_weathernext2`` (Dec 20, 2026 blend probe).
WeatherNext 2 lives on the ensemble API: all 64 members under
``google_weathernext2_ensemble`` (kept about three days) and an ensemble mean,
kept since about March 2026. This probe asks, for one PJM city:

* which model id serves the ensemble mean;
* which daily variables it has, and for how many forecast days;
* whether past forecasts at a fixed lead (``temperature_2m_previous_dayN``)
  exist, on which endpoint and since when; that decides how long a backtest
  can be.

About 100 light requests. Writes results/weathernext2/probe.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

_HERE = Path(__file__).parent
OUT = _HERE / "results" / "weathernext2" / "probe.json"

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FC_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

IDS = [
    "google_weathernext2_ensemble_mean",
    "google_weathernext2_ensemble_mean_seamless",
    "google_weathernext2_mean",
    "google_weathernext2_ensemble",
    "google_weathernext2",
]
ENDPOINTS = {"ensemble": ENSEMBLE_URL, "previous_runs": PREV_RUNS_URL,
             "forecast": FORECAST_URL}

LAT, LON = 39.95, -75.17  # Philadelphia

DAILY_ALL = ["temperature_2m_max", "temperature_2m_min", "apparent_temperature_max",
             "dew_point_2m_max", "wind_speed_10m_max"]
WEEKS = [("2026-03-02", "2026-03-08"), ("2026-04-06", "2026-04-12"),
         ("2026-07-06", "2026-07-12"), ("2026-11-02", "2026-11-08")]
LEADS = [1, 2, 7, 10, 14, 15]

S = requests.Session()
S.headers["User-Agent"] = "temperature-modeling-probe/1.0"


def get(url, params):
    for attempt in range(4):
        try:
            r = S.get(url, params=params, timeout=60)
        except requests.RequestException as exc:
            time.sleep(10 * (attempt + 1))
            last = {"error": "network: %s" % exc}
            continue
        if r.status_code == 429:
            time.sleep(65)
            last = {"error": "429 %s" % r.text[:150]}
            continue
        if r.status_code != 200:
            return {"error": "%s %s" % (r.status_code, r.text[:200])}
        time.sleep(0.5)
        return r.json()
    return last


def non_null(vals):
    vals = vals or []
    return round(sum(v is not None for v in vals) / len(vals), 3) if vals else 0.0


def last_day(vals):
    return max((i + 1 for i, v in enumerate(vals or []) if v is not None), default=0)


def keys_like(block, var):
    return {k: v for k, v in (block or {}).items() if k == var or k.startswith(var + "_")}


def main():
    out = {}
    for name, url in ENDPOINTS.items():
        for mid in IDS:
            rec = {}
            # Live daily, all five variables, then the three every model has.
            for tag, vars_ in (("daily_all", DAILY_ALL),
                               ("daily_core", ["temperature_2m_max", "temperature_2m_min",
                                               "wind_speed_10m_max"])):
                d = get(url, {"latitude": LAT, "longitude": LON, "models": mid,
                              "daily": ",".join(vars_), "forecast_days": 16,
                              "temperature_unit": "fahrenheit", "timezone": "auto"})
                if "error" in d:
                    rec[tag] = {"error": d["error"]}
                else:
                    dl = d.get("daily") or {}
                    rec[tag] = {"keys": sorted(dl)[:12], "n_keys": len(dl),
                                "days": {k: last_day(v) for k, v in dl.items()
                                         if k != "time" and "member" not in k}}
            if "error" in rec["daily_all"] and "error" in rec["daily_core"] and name != "previous_runs":
                out["%s|%s" % (name, mid)] = rec
                print(name, mid, json.dumps(rec)[:300], flush=True)
                continue
            # History at fixed leads.
            hv = ",".join("temperature_2m_previous_day%d" % k for k in LEADS)
            rec["history"] = {}
            for a, b in WEEKS:
                d = get(url, {"latitude": LAT, "longitude": LON, "models": mid,
                              "hourly": hv, "start_date": a, "end_date": b, "timezone": "UTC"})
                if "error" in d:
                    rec["history"][a] = {"error": d["error"]}
                    continue
                h = d.get("hourly") or {}
                rec["history"][a] = {
                    "lead%d" % k: non_null(next(iter(keys_like(h, "temperature_2m_previous_day%d" % k).values()), []))
                    for k in LEADS}
                rec["history"][a]["keys"] = sorted(h)[:10]
            # Plain hourly history (latest run per hour) for the same weeks.
            d = get(url, {"latitude": LAT, "longitude": LON, "models": mid,
                          "hourly": "temperature_2m", "start_date": WEEKS[2][0],
                          "end_date": WEEKS[2][1], "timezone": "UTC"})
            rec["plain_history_jul"] = ({"error": d["error"]} if "error" in d else
                                        {k: non_null(v) for k, v in (d.get("hourly") or {}).items()
                                         if k != "time"})
            out["%s|%s" % (name, mid)] = rec
            print(name, mid, json.dumps(rec)[:600], flush=True)

    # Historical-forecast API (stitched early leads), July week, for the record.
    for mid in IDS[:2]:
        d = get(HIST_FC_URL, {"latitude": LAT, "longitude": LON, "models": mid,
                              "hourly": "temperature_2m", "start_date": WEEKS[2][0],
                              "end_date": WEEKS[2][1], "timezone": "UTC"})
        out["historical_forecast|%s" % mid] = ({"error": d["error"]} if "error" in d else
                                               {k: non_null(v) for k, v in (d.get("hourly") or {}).items()
                                                if k != "time"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
