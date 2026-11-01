"""
Operational forecast-skill backtest.

The training-time evaluation in collect_*_load.py scores the load models with
ERA5 reanalysis temperatures -- the weather that actually happened. That
measures how well load is explained *given perfect weather foresight*, which
is not what a multi-day forecast product delivers. Reporting it as forecast
accuracy overstates operational skill, by an amount that grows with lead time.

This script replays production instead. For each issue date it feeds the model
only what a forecaster would have had at that moment -- Open-Meteo archived
previous-run temperatures at lead 1..N -- and scores the resulting load
predictions against realized load, broken out by lead.

The ERA5 perfect-foresight number is reported alongside as a reference row, so
the gap between explanatory skill and forecast skill is explicit rather than
implied.

Scope: leads 1-7. Open-Meteo's previous-runs archive exposes
temperature_2m_previous_day1..7; scoring leads 8-15 needs the raw GFS/GEFS run
archive (see fetch_gefs_bulk.py) and is not covered here.

Usage:
    python backtest_forecast_skill.py --iso caiso
    python backtest_forecast_skill.py --iso caiso --iso pjm
    python backtest_forecast_skill.py --iso caiso --max-lead 5 --refresh
"""

import argparse
import json
import statistics
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "src"))

_PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
_CACHE_DIR = _HERE / "api_cache" / "forecast_skill"
_MAX_LEAD_AVAILABLE = 7


def _ACCEPTS_LOAD_SEED(model):
    import inspect
    sig = inspect.signature(model.predict_with_uncertainty)
    return "recent_actual_loads_mw" in sig.parameters


# ---------------------------------------------------------------------------
# ISO registry
# ---------------------------------------------------------------------------

def _iso_config(iso: str) -> dict:
    if iso == "caiso":
        from temperature_modeling.caiso import CAISO_LOAD_LOCATIONS
        from temperature_modeling.caiso_load import (
            load_caiso_model, weighted_avg_temp_f_caiso,
        )
        return {
            "locations": CAISO_LOAD_LOCATIONS,
            "weighted_avg_fn": weighted_avg_temp_f_caiso,
            "model": load_caiso_model(),
            "training": _HERE / "api_cache" / "caiso_load_training.json",
        }
    if iso == "pjm":
        from temperature_modeling.pjm import PJM_LOAD_LOCATIONS
        from temperature_modeling.pjm_load import load_load_model, weighted_avg_temp_f
        return {
            "locations": PJM_LOAD_LOCATIONS,
            "weighted_avg_fn": weighted_avg_temp_f,
            "model": load_load_model(),
            "training": _HERE / "api_cache" / "pjm_load_training.json",
        }
    raise SystemExit("unsupported iso %r (have: caiso, pjm)" % iso)


# ---------------------------------------------------------------------------
# Weather: archived previous runs, one call per location, cached to disk
# ---------------------------------------------------------------------------

def _slug(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label).lower()


def _fetch_location(iso, loc, start, end, max_lead, session, refresh):
    """Hourly analysis + previous-run temps for one location, in degC."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _CACHE_DIR / ("%s_%s_%s_%s_L%d.json" % (iso, _slug(loc["label"]), start, end, max_lead))
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))

    hourly = ["temperature_2m"] + [
        "temperature_2m_previous_day%d" % lead for lead in range(1, max_lead + 1)
    ]
    params = {
        "latitude": loc["lat"], "longitude": loc["lon"],
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "hourly": ",".join(hourly),
        "timezone": "UTC",            # matches the ERA5 path in _era5.py
    }
    for attempt in range(5):
        r = session.get(_PREV_RUNS_URL, params=params, timeout=120)
        if r.status_code == 200:
            data = r.json()
            cache.write_text(json.dumps(data), encoding="utf-8")
            return data
        if r.status_code in (429, 500, 502, 503):
            wait = 20 * (attempt + 1)
            print("      HTTP %d, retrying in %ds" % (r.status_code, wait), flush=True)
            time.sleep(wait)
            continue
        raise SystemExit("Open-Meteo HTTP %d: %s" % (r.status_code, r.text[:200]))
    raise SystemExit("Open-Meteo: exhausted retries")


def _daily_stats(data, var):
    """Hourly series -> {date: (mean, max, min)} in degC, UTC days."""
    times = data["hourly"]["time"]
    vals = data["hourly"].get(var)
    if vals is None:
        return {}
    buckets = {}
    for t, v in zip(times, vals):
        if v is None:
            continue
        buckets.setdefault(date.fromisoformat(t[:10]), []).append(v)
    return {
        d: (statistics.mean(vs), max(vs), min(vs))
        for d, vs in buckets.items() if vs
    }


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def run_iso(iso, max_lead, refresh, session, seed_loads=False):
    cfg = _iso_config(iso)
    locations, wavg, model = cfg["locations"], cfg["weighted_avg_fn"], cfg["model"]

    rows = json.loads(cfg["training"].read_text(encoding="utf-8"))
    actual = {date.fromisoformat(r["date"]): r["actual_load_mw"] for r in rows}
    all_dates = sorted(actual)

    # The same split collect_*_load.py uses to report its test metrics.
    n_test = max(1, int(len(all_dates) * 0.2))
    test_dates = all_dates[-n_test:]
    t_start, t_end = test_dates[0], test_dates[-1]

    print("\n" + "=" * 72)
    print("%s  --  test window %s .. %s (%d days, held out from training)"
          % (iso.upper(), t_start, t_end, len(test_dates)))
    print("=" * 72)

    fetch_start = t_start - timedelta(days=10)   # lag history + issue-date runway
    print("  Fetching archived runs for %d locations (leads 1..%d) ..."
          % (len(locations), max_lead))

    wx = {}
    for i, loc in enumerate(locations, 1):
        raw = _fetch_location(iso, loc, fetch_start, t_end, max_lead, session, refresh)
        series = {"analysis": _daily_stats(raw, "temperature_2m")}
        for lead in range(1, max_lead + 1):
            series[lead] = _daily_stats(raw, "temperature_2m_previous_day%d" % lead)
        wx[loc["label"]] = series
        print("    [%d/%d] %s" % (i, len(locations), loc["label"]), flush=True)

    def blend_analysis(d, idx=0):
        """Weighted ISO temp for date d from observed analysis."""
        vals = {}
        for loc in locations:
            stat = wx[loc["label"]]["analysis"].get(d)
            if stat is not None:
                vals[loc["label"]] = stat[idx]
        return wavg(vals) if vals else None

    # ---- forecast replay: issue date t, horizon t+1 .. t+max_lead ---------
    per_lead = {lead: [] for lead in range(1, max_lead + 1)}
    for target0 in test_dates:
        t = target0 - timedelta(days=1)
        dates_h = [t + timedelta(days=i + 1) for i in range(max_lead)]

        temps_c, hi_c, lo_c = {}, {}, {}
        complete = True
        for loc in locations:
            series = wx[loc["label"]]
            a, b, c = [], [], []
            for i, d in enumerate(dates_h):
                stat = series.get(i + 1, {}).get(d)   # date t+i+1 has lead i+1
                if stat is None:
                    complete = False
                    break
                a.append(stat[0])
                b.append(stat[1])
                c.append(stat[2])
            if not complete:
                break
            temps_c[loc["label"]] = a
            hi_c[loc["label"]] = b
            lo_c[loc["label"]] = c
        if not complete:
            continue

        # Lag history: observed analysis up to and including the issue date.
        recent = [blend_analysis(t - timedelta(days=k)) for k in range(6, -1, -1)]
        if any(v is None for v in recent):
            continue

        kwargs = dict(
            forecast_temps_c=temps_c, forecast_hi_c=hi_c, forecast_lo_c=lo_c,
            gefs_spread_c={}, forecast_dates=dates_h,
            recent_avg_temps_f=recent,
            locations=locations, weighted_avg_fn=wavg,
        )
        # Seed the autoregressive load lags from realized load up to the issue
        # date. The model is trained with them, so starting the recursion from
        # zeros (what precache_forecasts.py currently does) is train/serve skew,
        # not a property of the forecast problem. Only PJM's class accepts the
        # seed; CAISO/ERCOT/MISO override predict_with_uncertainty without it.
        if seed_loads and _ACCEPTS_LOAD_SEED(model):
            hist = [actual.get(t - timedelta(days=k)) for k in range(6, -1, -1)]
            if any(v is None for v in hist):
                continue
            kwargs["recent_actual_loads_mw"] = hist

        try:
            fcs = model.predict_with_uncertainty(**kwargs)
        except Exception as exc:
            print("    predict failed for issue %s: %s: %s"
                  % (t, type(exc).__name__, exc))
            continue

        for f in fcs:
            lead = (f.valid_date - t).days
            if lead in per_lead and f.valid_date in actual:
                per_lead[lead].append((f.mean_load_mw, actual[f.valid_date]))

    # ---- reference: ERA5 perfect foresight, same model, same days --------
    perfect = []
    for d in test_dates:
        temps_c, hi_c, lo_c = {}, {}, {}
        ok = True
        for loc in locations:
            stat = wx[loc["label"]]["analysis"].get(d)
            if stat is None:
                ok = False
                break
            temps_c[loc["label"]] = [stat[0]]
            hi_c[loc["label"]] = [stat[1]]
            lo_c[loc["label"]] = [stat[2]]
        if not ok:
            continue
        recent = [blend_analysis(d - timedelta(days=k)) for k in range(7, 0, -1)]
        if any(v is None for v in recent):
            continue
        pk = dict(
            forecast_temps_c=temps_c, forecast_hi_c=hi_c, forecast_lo_c=lo_c,
            gefs_spread_c={}, forecast_dates=[d], recent_avg_temps_f=recent,
            locations=locations, weighted_avg_fn=wavg,
        )
        if seed_loads and _ACCEPTS_LOAD_SEED(model):
            hist = [actual.get(d - timedelta(days=k)) for k in range(7, 0, -1)]
            if any(v is None for v in hist):
                continue
            pk["recent_actual_loads_mw"] = hist
        try:
            fcs = model.predict_with_uncertainty(**pk)
        except Exception:
            continue
        if fcs and d in actual:
            perfect.append((fcs[0].mean_load_mw, actual[d]))

    return {"iso": iso, "window": (t_start, t_end),
            "per_lead": per_lead, "perfect": perfect}


def _metrics(pairs):
    if not pairs:
        return None
    errs = [p - a for p, a in pairs]
    return {
        "n": len(pairs),
        "mape": statistics.mean(abs(p - a) / a * 100 for p, a in pairs),
        "mae": statistics.mean(abs(e) for e in errs),
        "rmse": (statistics.mean(e * e for e in errs)) ** 0.5,
        "bias": statistics.mean(errs),
    }


def report(res):
    print("\n  %s  skill by lead time" % res["iso"].upper())
    print("  %6s  %5s  %8s  %9s  %9s  %9s"
          % ("Lead", "N", "MAPE %", "MAE MW", "RMSE MW", "Bias MW"))
    print("  " + "-" * 58)
    pm = _metrics(res["perfect"])
    if pm:
        print("  %6s  %5d  %8.2f  %9.0f  %9.0f  %9.0f"
              % ("ERA5*", pm["n"], pm["mape"], pm["mae"], pm["rmse"], pm["bias"]))
    for lead in sorted(res["per_lead"]):
        m = _metrics(res["per_lead"][lead])
        if m:
            print("  %6d  %5d  %8.2f  %9.0f  %9.0f  %9.0f"
                  % (lead, m["n"], m["mape"], m["mae"], m["rmse"], m["bias"]))
    print("\n  * ERA5 = perfect weather foresight (what the whitepaper reports).")
    print("    Rows 1..N = operational skill using only the forecast that was")
    print("    actually available that many days ahead.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", action="append", default=None,
                    help="iso to score (repeatable); default caiso+pjm")
    ap.add_argument("--max-lead", type=int, default=_MAX_LEAD_AVAILABLE)
    ap.add_argument("--refresh", action="store_true", help="ignore cached weather")
    ap.add_argument("--seed-loads", action="store_true",
                    help="seed autoregressive load lags from realized load")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.max_lead > _MAX_LEAD_AVAILABLE:
        raise SystemExit("--max-lead capped at %d (previous-runs archive limit)"
                         % _MAX_LEAD_AVAILABLE)

    isos = args.iso or ["caiso", "pjm"]
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})

    out = []
    for iso in isos:
        res = run_iso(iso, args.max_lead, args.refresh, session, args.seed_loads)
        report(res)
        out.append(res)

    if args.json_out:
        payload = [
            {"iso": r["iso"],
             "window": [str(r["window"][0]), str(r["window"][1])],
             "perfect_foresight": _metrics(r["perfect"]),
             "by_lead": {str(k): _metrics(v) for k, v in r["per_lead"].items()}}
            for r in out
        ]
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("\nWrote %s" % args.json_out)


if __name__ == "__main__":
    main()
