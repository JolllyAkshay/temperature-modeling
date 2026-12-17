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

Weather sources (--source):

  prevruns  Open-Meteo previous-runs archive, temperature_2m_previous_day1..7.
            Leads 1-7 only. The default when --max-lead <= 7.

  gefs      NOAA GEFS 00Z ensemble-mean archive on AWS S3 (the same 0.5 deg
            pgrb2a files fetch_gefs_bulk.py reads). Leads 1-15; the default
            when --max-lead > 7. Each issue date's whole horizon comes from
            that day's 00Z run, so leads 8-15 go through the same recursion
            the model runs in production: days 1-7 feed the temperature and
            load lags of days 8-15.

            Daily stats are built on UTC days, like _daily_stats() below:
              mean = average of TMP 2m at 00/06/12/18Z
              max  = max of the four 6-hourly TMAX windows ending 06..24Z
              min  = min of the four 6-hourly TMIN windows
            Observed temperatures (lag history and the ERA5* reference row)
            still come from Open-Meteo's temperature_2m, so both sources share
            the same history and differ only in the forecast they feed.

            Caveat: production feeds the model Open-Meteo's deterministic GFS,
            not the GEFS mean, and the mean is smoother at long leads: by day
            10 its swings around normal are about half the observed ones, and
            fed through a load curve that rises faster on cold days than it
            falls on mild ones that reads low (see diagnose_forecast_bias.py).
            --gefs-member c00 scores the GEFS control run instead, a single
            unsmoothed run like production's. Running --source gefs
            --max-lead 7 on the same window shows how far the two sources sit
            apart where both exist.

            Volume: ~61 forecast hours x 3 fields x ~0.2 MB, about 40 MB per
            issue date, cached per date under api_cache/forecast_skill/gefs/.
            A full test window is several GB; --issue-stride N scores every
            Nth issue date to cut that.

Usage:
    python backtest_forecast_skill.py --iso caiso
    python backtest_forecast_skill.py --iso caiso --iso pjm
    python backtest_forecast_skill.py --iso caiso --max-lead 5 --refresh
    python backtest_forecast_skill.py --iso all --max-lead 15 --seed-loads
    python backtest_forecast_skill.py --iso pjm --max-lead 15 --issue-stride 3
"""

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import requests

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "src"))

_PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
_CACHE_DIR = _HERE / "api_cache" / "forecast_skill"
_MAX_LEAD_PREV_RUNS = 7      # previous-runs archive limit
_MAX_LEAD_GEFS = 15          # the product's horizon
_MAX_LEAD_AVAILABLE = _MAX_LEAD_PREV_RUNS   # old name, kept for importers
_GEFS_CACHE_DIR = _CACHE_DIR / "gefs"
_GEFS_VARS = ("TMP", "TMAX", "TMIN")
_ALL_ISOS = ["caiso", "pjm", "ercot", "miso", "nyiso", "isone", "spp"]


def _ACCEPTS_LOAD_SEED(model):
    import inspect
    sig = inspect.signature(model.predict_with_uncertainty)
    return "recent_actual_loads_mw" in sig.parameters


# ---------------------------------------------------------------------------
# ISO registry
# ---------------------------------------------------------------------------

def _iso_locations(iso: str) -> list:
    """An ISO's weather locations, without loading its model."""
    import importlib
    if iso not in _ALL_ISOS:
        raise SystemExit("unsupported iso %r (have: %s)" % (iso, ", ".join(_ALL_ISOS)))
    geo = importlib.import_module("temperature_modeling.%s" % iso)
    return getattr(geo, "%s_LOAD_LOCATIONS" % iso.upper())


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
    if iso in ("ercot", "miso", "nyiso", "isone", "spp"):
        import importlib
        from temperature_modeling.pjm_load import load_load_model
        geo = importlib.import_module("temperature_modeling.%s" % iso)
        mod = importlib.import_module("temperature_modeling.%s_load" % iso)
        return {
            "locations": getattr(geo, "%s_LOAD_LOCATIONS" % iso.upper()),
            "weighted_avg_fn": getattr(mod, "weighted_avg_temp_f_%s" % iso),
            # Same loader precache_forecasts.py uses for every ISO.
            "model": load_load_model(getattr(mod, "_%s_MODEL_PATH" % iso.upper())),
            "training": _HERE / "api_cache" / ("%s_load_training.json" % iso),
        }
    raise SystemExit("unsupported iso %r (have: %s)" % (iso, ", ".join(_ALL_ISOS)))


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
# Weather: GEFS 00Z ensemble-mean runs (leads 1-15), one cache file per run
# ---------------------------------------------------------------------------

def _get_with_retry(session, url, headers=None, tries=4):
    """GET that returns None on 404 and raises after repeated other failures.

    Raising (where _era5._gefs_fetch_grib_bytes returns None) keeps a
    transient S3 error from being cached as a missing forecast.
    """
    err = None
    for attempt in range(tries):
        try:
            r = session.get(url, headers=headers, timeout=60)
        except requests.RequestException as exc:
            err = "%s: %s" % (type(exc).__name__, exc)
        else:
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                return None
            err = "HTTP %d" % r.status_code
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("%s: %s" % (url, err))


def _gefs_fetch_fields(session, init, fhour, wanted, member="avg"):
    """GRIB2 bytes of the 2 m fields in *wanted* from one GEFS file.

    member is "avg" (ensemble mean), "c00" (control) or "p01".."p30".

    Reads the .idx once and byte-ranges each field. Returns {var: bytes} for
    the fields present, or None if this forecast hour isn't in the archive.
    """
    from temperature_modeling._era5 import _GEFS_S3_BASE, _GEFS_SUBDIR

    url = "%s/gefs.%s/00/%s/ge%s.t00z.pgrb2a.0p50.f%03d" % (
        _GEFS_S3_BASE, init.strftime("%Y%m%d"), _GEFS_SUBDIR, member, fhour)
    r = _get_with_retry(session, url + ".idx")
    if r is None:
        return None
    lines = r.text.strip().split("\n")
    out = {}
    for var in wanted:
        tag = ":%s:2 m above ground:" % var
        i = next((k for k, line in enumerate(lines) if tag in line), None)
        if i is None:
            continue
        start = int(lines[i].split(":")[1])
        end = str(int(lines[i + 1].split(":")[1]) - 1) if i + 1 < len(lines) else ""
        rr = _get_with_retry(session, url, headers={"Range": "bytes=%d-%s" % (start, end)})
        if rr is not None:
            out[var] = rr.content
    return out


def _gefs_daily(samples, max_lead):
    """{(var, fhour): degC} for one point -> {lead: (mean, max, min)}.

    Lead L is the UTC day init+L, i.e. forecast hours 24L .. 24L+24. A lead is
    kept only if all twelve samples it needs are present.
    """
    out = {}
    for lead in range(1, max_lead + 1):
        h0 = 24 * lead
        tmp = [samples.get(("TMP", h0 + k)) for k in (0, 6, 12, 18)]
        tmax = [samples.get(("TMAX", h0 + k)) for k in (6, 12, 18, 24)]
        tmin = [samples.get(("TMIN", h0 + k)) for k in (6, 12, 18, 24)]
        if None in tmp or None in tmax or None in tmin:
            continue
        out[lead] = (statistics.mean(tmp), max(tmax), min(tmin))
    return out


def _gefs_fetch_run(init, points, max_lead, refresh, member="avg"):
    """One 00Z GEFS run -> {(lat, lon): {lead: (mean, max, min)}}, degC.

    member "avg" is the ensemble mean; "c00" the control; "pNN" a perturbed
    member. Each member is cached in its own file.
    """
    from temperature_modeling._era5 import (
        _gefs_extract_points, _gefs_load_eccodes, _loc_key,
    )

    _GEFS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if member == "avg" else "_" + member
    cache = _GEFS_CACHE_DIR / ("%s%s.json" % (init.strftime("%Y%m%d"), suffix))
    keys = {_loc_key(lat, lon): (lat, lon) for lat, lon in points}

    stored = None
    if cache.exists() and not refresh:
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored.get("max_lead", 0) < max_lead:
            stored = None
    if stored and set(keys) <= set(stored["points"]):
        return {
            keys[k]: {int(lead): tuple(v) for lead, v in stored["points"][k].items()
                      if int(lead) <= max_lead}
            for k in keys
        }

    eccodes = _gefs_load_eccodes()
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})

    samples = {p: {} for p in points}
    last = 24 * max_lead + 24
    for fhour in range(24, last + 1, 6):
        wanted = [v for v in _GEFS_VARS if not (v == "TMP" and fhour == last)]
        fields = _gefs_fetch_fields(session, init, fhour, wanted, member)
        if fields is None:
            continue                      # this hour isn't archived
        for var, raw in fields.items():
            for p, v in _gefs_extract_points(eccodes, raw, points, True).items():
                samples[p][(var, fhour)] = v

    result = {p: _gefs_daily(samples[p], max_lead) for p in points}

    merged = dict(stored["points"]) if stored else {}
    for p, by_lead in result.items():
        merged[_loc_key(*p)] = {str(lead): list(v) for lead, v in by_lead.items()}
    tmp = cache.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"max_lead": max_lead, "points": merged}),
                   encoding="utf-8")
    tmp.replace(cache)
    return result


def _gefs_fetch_runs(inits, points, max_lead, refresh, workers, member="avg"):
    """Fetch many runs in parallel. A run that fails is reported and skipped."""
    runs = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_gefs_fetch_run, d, points, max_lead, refresh, member): d
                for d in inits}
        for i, fut in enumerate(as_completed(futs), 1):
            d = futs[fut]
            try:
                runs[d] = fut.result()
            except Exception as exc:
                print("    GEFS %s failed: %s" % (d, exc), flush=True)
            if i % 10 == 0 or i == len(futs):
                print("    GEFS %s runs %d/%d" % (member, i, len(futs)), flush=True)
    return runs


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def _replay(issue_dates, wx, locations, wavg, model, actual, max_lead,
            seed_loads, blend_analysis, records=None, extra_inputs=None):
    """Forecast replay: issue date t, horizon t+1 .. t+max_lead.

    extra_inputs, if given, is called with the forecast dates and returns
    extra predict_with_uncertainty keyword arguments (apparent temperature,
    dewpoint, wind). Without it those inputs are absent, as before.

    wx[label][lead][d] is the forecast for date d issued lead days earlier.
    Returns {lead: [(predicted_mw, actual_mw), ...]}. If records is a list,
    (issue_date, lead, predicted_mw) is appended for every prediction made.
    """
    per_lead = {lead: [] for lead in range(1, max_lead + 1)}
    for t in issue_dates:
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
        if extra_inputs is not None:
            kwargs.update(extra_inputs(dates_h))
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
            if records is not None and lead in per_lead:
                records.append((t, lead, f.mean_load_mw))
            if lead in per_lead and f.valid_date in actual:
                per_lead[lead].append((f.mean_load_mw, actual[f.valid_date]))
    return per_lead


def load_inputs(iso, max_lead, refresh, session, source="prevruns",
                issue_stride=1, gefs_points=None, gefs_workers=4, gefs_member="avg"):
    """Model, actuals, test window and weather for one ISO's replay.

    Shared by run_iso and diagnose_forecast_bias.py so both replay exactly
    the same issue dates with exactly the same inputs.
    """
    try:
        cfg = _iso_config(iso)
    except FileNotFoundError as exc:
        raise SystemExit("%s: trained model not found (%s)" % (iso, exc))
    locations, wavg, model = cfg["locations"], cfg["weighted_avg_fn"], cfg["model"]
    if model is None:
        raise SystemExit("%s: trained model not found" % iso)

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

    # Issue date t forecasts t+1 .. t+max_lead; the first target is t_start.
    issue_dates = [d - timedelta(days=1) for d in test_dates][::issue_stride]

    fetch_start = t_start - timedelta(days=10)   # lag history + issue-date runway
    prev_leads = max_lead if source == "prevruns" else 0
    print("  Fetching %s for %d locations (leads 1..%d, %d issue dates) ..."
          % ("archived runs" if source == "prevruns" else "observed temps",
             len(locations), max_lead, len(issue_dates)))

    wx = {}
    for i, loc in enumerate(locations, 1):
        raw = _fetch_location(iso, loc, fetch_start, t_end, prev_leads, session, refresh)
        series = {"analysis": _daily_stats(raw, "temperature_2m")}
        for lead in range(1, prev_leads + 1):
            series[lead] = _daily_stats(raw, "temperature_2m_previous_day%d" % lead)
        wx[loc["label"]] = series
        print("    [%d/%d] %s" % (i, len(locations), loc["label"]), flush=True)

    if source == "gefs":
        # gefs_points covers every ISO in this run, so each GEFS file is read
        # once and the next ISO's overlapping issue dates come from cache.
        points = gefs_points or [(loc["lat"], loc["lon"]) for loc in locations]
        print("  Fetching GEFS 00Z %s runs (%d points) ..."
              % ("ensemble-mean" if gefs_member == "avg" else gefs_member, len(points)))
        runs = _gefs_fetch_runs(issue_dates, points, max_lead, refresh, gefs_workers,
                                gefs_member)
        for loc in locations:
            p = (loc["lat"], loc["lon"])
            for lead in range(1, max_lead + 1):
                wx[loc["label"]][lead] = {
                    init + timedelta(days=lead): run[p][lead]
                    for init, run in runs.items() if lead in run.get(p, {})
                }

    def blend_analysis(d, idx=0):
        """Weighted ISO temp for date d from observed analysis."""
        vals = {}
        for loc in locations:
            stat = wx[loc["label"]]["analysis"].get(d)
            if stat is not None:
                vals[loc["label"]] = stat[idx]
        return wavg(vals) if vals else None

    return {"iso": iso, "source": source, "locations": locations, "wavg": wavg,
            "model": model, "actual": actual, "test_dates": test_dates,
            "train_dates": all_dates[:-n_test],
            "issue_dates": issue_dates, "wx": wx, "blend_analysis": blend_analysis}


def run_iso(iso, max_lead, refresh, session, seed_loads=False,
            source="prevruns", issue_stride=1, gefs_points=None, gefs_workers=4,
            gefs_member="avg"):
    ctx = load_inputs(iso, max_lead, refresh, session, source=source,
                      issue_stride=issue_stride, gefs_points=gefs_points,
                      gefs_workers=gefs_workers, gefs_member=gefs_member)
    locations, wavg, model = ctx["locations"], ctx["wavg"], ctx["model"]
    actual, test_dates, wx = ctx["actual"], ctx["test_dates"], ctx["wx"]
    issue_dates, blend_analysis = ctx["issue_dates"], ctx["blend_analysis"]
    t_start, t_end = test_dates[0], test_dates[-1]

    per_lead = _replay(issue_dates, wx, locations, wavg, model, actual,
                       max_lead, seed_loads, blend_analysis)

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

    return {"iso": iso, "window": (t_start, t_end), "source": source,
            "n_issues": len(issue_dates),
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
    print("\n  %s  skill by lead time  (forecast: %s, %d issue dates)"
          % (res["iso"].upper(), res["source"], res["n_issues"]))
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


def report_summary(results):
    """MAPE % by lead (rows) and ISO (columns), for runs over several ISOs."""
    if len(results) < 2:
        return
    leads = sorted({lead for r in results for lead in r["per_lead"]})
    print("\n  MAPE %% by lead time and ISO  (forecast: %s)" % results[0]["source"])
    print("  %6s" % "Lead" + "".join("  %7s" % r["iso"].upper() for r in results))
    print("  " + "-" * (6 + 9 * len(results)))
    rows = [("ERA5*", [_metrics(r["perfect"]) for r in results])]
    rows += [(str(lead), [_metrics(r["per_lead"].get(lead, [])) for r in results])
             for lead in leads]
    for label, ms in rows:
        print("  %6s" % label + "".join(
            "  %7.2f" % m["mape"] if m else "  %7s" % "-" for m in ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", action="append", default=None,
                    help="iso to score (repeatable, or 'all'); default caiso+pjm")
    ap.add_argument("--max-lead", type=int, default=_MAX_LEAD_PREV_RUNS)
    ap.add_argument("--source", choices=["auto", "prevruns", "gefs"], default="auto",
                    help="forecast weather archive; auto = prevruns up to lead %d, "
                         "gefs beyond" % _MAX_LEAD_PREV_RUNS)
    ap.add_argument("--issue-stride", type=int, default=1,
                    help="score every Nth issue date (cuts GEFS download volume)")
    ap.add_argument("--gefs-workers", type=int, default=4,
                    help="GEFS runs fetched in parallel")
    ap.add_argument("--gefs-member", default="avg",
                    help="GEFS member for --source gefs: avg (ensemble mean, default), "
                         "c00 (control, a single unsmoothed run like production's "
                         "deterministic GFS) or p01..p30")
    ap.add_argument("--refresh", action="store_true", help="ignore cached weather")
    ap.add_argument("--seed-loads", action="store_true",
                    help="seed autoregressive load lags from realized load")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    source = args.source
    if source == "auto":
        source = "prevruns" if args.max_lead <= _MAX_LEAD_PREV_RUNS else "gefs"
    cap = _MAX_LEAD_PREV_RUNS if source == "prevruns" else _MAX_LEAD_GEFS
    if not 1 <= args.max_lead <= cap:
        raise SystemExit("--max-lead must be 1..%d for --source %s" % (cap, source))
    if args.issue_stride < 1:
        raise SystemExit("--issue-stride must be >= 1")

    isos = args.iso or ["caiso", "pjm"]
    if "all" in isos:
        isos = list(_ALL_ISOS)
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})

    gefs_points = None
    if source == "gefs":
        # Every requested ISO's points, so each GEFS file is decoded once.
        gefs_points = sorted({(loc["lat"], loc["lon"])
                              for iso in isos for loc in _iso_locations(iso)})

    out = []
    for iso in isos:
        res = run_iso(iso, args.max_lead, args.refresh, session, args.seed_loads,
                      source=source, issue_stride=args.issue_stride,
                      gefs_points=gefs_points, gefs_workers=args.gefs_workers,
                      gefs_member=args.gefs_member)
        report(res)
        out.append(res)
    report_summary(out)

    if args.json_out:
        payload = [
            {"iso": r["iso"],
             "source": r["source"],
             "issue_stride": args.issue_stride,
             "gefs_member": args.gefs_member if r["source"] == "gefs" else None,
             "window": [str(r["window"][0]), str(r["window"][1])],
             "perfect_foresight": _metrics(r["perfect"]),
             "by_lead": {str(k): _metrics(v) for k, v in r["per_lead"].items()}}
            for r in out
        ]
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("\nWrote %s" % args.json_out)


if __name__ == "__main__":
    main()
