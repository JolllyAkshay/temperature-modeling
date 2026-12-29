"""
Pre-generate forecast caches for NYISO, ISO-NE, and SPP so HuggingFace
returns results instantly without recomputing on every page load.

Usage:
    python precache_forecasts.py
"""
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "src"))

from temperature_modeling._era5 import fetch_era5_daily
from temperature_modeling.models import Coordinates
from temperature_modeling.pjm import PJM_LOAD_LOCATIONS
from temperature_modeling.pjm_load import (
    LoadCorrectionModel,
    _build_features,
    load_load_model,
    fetch_era5_daily_hi_lo,
    fetch_gefs_spread,
    run_load_backtest,
    fetch_pjm_official_comparison,
    fetch_pjm_dataminer_7day,
    weighted_avg_temp_f as weighted_avg_temp_f_pjm,
    _MODEL_PATH as _PJM_MODEL_PATH,
)
from temperature_modeling import level_correction
from temperature_modeling import weather_blend
from temperature_modeling.net_load import fetch_net_load_forecast
from temperature_modeling.price_forecast import forecast_prices

from temperature_modeling.caiso import CAISO_LOAD_LOCATIONS
from temperature_modeling.caiso_load import (
    weighted_avg_temp_f_caiso, _CAISO_MODEL_PATH,
    fetch_caiso_official_comparison, fetch_caiso_oasis_7day,
)
from temperature_modeling.ercot import ERCOT_LOAD_LOCATIONS
from temperature_modeling.ercot_load import (
    weighted_avg_temp_f_ercot, _ERCOT_MODEL_PATH,
    fetch_ercot_official_comparison, fetch_ercot_7day,
)
from temperature_modeling.miso import MISO_LOAD_LOCATIONS
from temperature_modeling.miso_load import (
    weighted_avg_temp_f_miso, _MISO_MODEL_PATH,
    fetch_miso_official_comparison, fetch_miso_7day,
)
from temperature_modeling.nyiso import NYISO_LOAD_LOCATIONS
from temperature_modeling.nyiso_load import (
    weighted_avg_temp_f_nyiso, _NYISO_MODEL_PATH, fetch_nyiso_official_comparison,
)
from temperature_modeling.isone import ISONE_LOAD_LOCATIONS
from temperature_modeling.isone_load import (
    weighted_avg_temp_f_isone, _ISONE_MODEL_PATH, fetch_isone_official_comparison,
)
from temperature_modeling.spp import SPP_LOAD_LOCATIONS
from temperature_modeling.spp_load import (
    weighted_avg_temp_f_spp, _SPP_MODEL_PATH, fetch_spp_official_comparison,
)

_API_CACHE = _HERE / "api_cache"

_ISOS = {
    "pjm": dict(
        locations=PJM_LOAD_LOCATIONS,
        weighted_avg_fn=weighted_avg_temp_f_pjm,
        model_path=_PJM_MODEL_PATH,
        cache_file=_API_CACHE / "pjm_forecast_cache.json",
        comparison_fn=fetch_pjm_official_comparison,
        bench_fn=fetch_pjm_dataminer_7day,
        bench_key="pjm_7day",
        training_path=_API_CACHE / "pjm_load_training.json",
    ),
    "caiso": dict(
        locations=CAISO_LOAD_LOCATIONS,
        weighted_avg_fn=weighted_avg_temp_f_caiso,
        model_path=_CAISO_MODEL_PATH,
        cache_file=_API_CACHE / "caiso_forecast_cache.json",
        comparison_fn=fetch_caiso_official_comparison,
        bench_fn=fetch_caiso_oasis_7day,
        bench_key="oasis_7day",
        training_path=_API_CACHE / "caiso_load_training.json",
    ),
    "ercot": dict(
        locations=ERCOT_LOAD_LOCATIONS,
        weighted_avg_fn=weighted_avg_temp_f_ercot,
        model_path=_ERCOT_MODEL_PATH,
        cache_file=_API_CACHE / "ercot_forecast_cache.json",
        comparison_fn=fetch_ercot_official_comparison,
        bench_fn=fetch_ercot_7day,
        bench_key="ercot_7day",
        training_path=_API_CACHE / "ercot_load_training.json",
    ),
    "miso": dict(
        locations=MISO_LOAD_LOCATIONS,
        weighted_avg_fn=weighted_avg_temp_f_miso,
        model_path=_MISO_MODEL_PATH,
        cache_file=_API_CACHE / "miso_forecast_cache.json",
        comparison_fn=fetch_miso_official_comparison,
        bench_fn=fetch_miso_7day,
        bench_key="miso_7day",
        training_path=_API_CACHE / "miso_load_training.json",
    ),
    "nyiso": dict(
        locations=NYISO_LOAD_LOCATIONS,
        weighted_avg_fn=weighted_avg_temp_f_nyiso,
        model_path=_NYISO_MODEL_PATH,
        cache_file=_API_CACHE / "nyiso_forecast_cache.json",
        comparison_fn=fetch_nyiso_official_comparison,
        bench_fn=lambda s: {},
        bench_key="nyiso_7day",
        training_path=_API_CACHE / "nyiso_load_training.json",
    ),
    "isone": dict(
        locations=ISONE_LOAD_LOCATIONS,
        weighted_avg_fn=weighted_avg_temp_f_isone,
        model_path=_ISONE_MODEL_PATH,
        cache_file=_API_CACHE / "isone_forecast_cache.json",
        comparison_fn=fetch_isone_official_comparison,
        bench_fn=lambda s: {},
        bench_key="isone_7day",
        training_path=_API_CACHE / "isone_load_training.json",
    ),
    "spp": dict(
        locations=SPP_LOAD_LOCATIONS,
        weighted_avg_fn=weighted_avg_temp_f_spp,
        model_path=_SPP_MODEL_PATH,
        cache_file=_API_CACHE / "spp_forecast_cache.json",
        comparison_fn=fetch_spp_official_comparison,
        bench_fn=lambda s: {},
        bench_key="spp_7day",
        training_path=_API_CACHE / "spp_load_training.json",
    ),
}


def _fetch_one(label, lat, lon, session, forecast_days=15, past_days=0):
    """GFS daily weather for one location.

    With past_days > 0 the same request also returns that many days before
    today (Open-Meteo's archived analyses), under "past"; the forecast fields
    stay exactly as they are without it.
    """
    try:
        params = {
            "latitude": lat, "longitude": lon,
            "daily": ("temperature_2m_max,temperature_2m_min,"
                      "apparent_temperature_max,"
                      "dew_point_2m_max,"
                      "wind_speed_10m_max"),
            "forecast_days": forecast_days,
            "temperature_unit": "fahrenheit",
            "timezone": "auto",
        }
        if past_days:
            params["past_days"] = past_days
        r = session.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=30)
        r.raise_for_status()
        d = r.json()["daily"]

        def part(key, lo, hi):
            v = d.get(key)
            return v[lo:hi] if v is not None else None

        n = len(d["time"])
        cut = min(past_days, n)
        out = {
            "label": label, "dates": d["time"][cut:],
            "hi": part("temperature_2m_max", cut, n), "lo": part("temperature_2m_min", cut, n),
            "apparent_hi":  part("apparent_temperature_max", cut, n),
            "dewpoint_hi":  part("dew_point_2m_max", cut, n),   # °F (temperature_unit=fahrenheit)
            "wind_kph":     part("wind_speed_10m_max", cut, n),  # km/h (independent of temp unit)
        }
        if past_days:
            out["past"] = {
                "dates": d["time"][:cut],
                "hi": part("temperature_2m_max", 0, cut), "lo": part("temperature_2m_min", 0, cut),
                "apparent_hi": part("apparent_temperature_max", 0, cut),
                "dewpoint_hi": part("dew_point_2m_max", 0, cut),
                "wind_kph": part("wind_speed_10m_max", 0, cut),
            }
        return out
    except Exception as exc:
        log.warning("Open-Meteo error for %s: %s", label, exc)
        return None


def _fetch_blend(loc, session, model_ids):
    """The other weather models' daily forecast for one location, or None."""
    try:
        return weather_blend.fetch_models(loc["lat"], loc["lon"], session, model_ids)
    except Exception as exc:
        log.warning("Weather blend fetch failed for %s (%s); keeping %s only",
                    loc["label"], exc, weather_blend.BASE_MODEL)
        return None


def _past_weather(past: dict) -> dict:
    """{date: {"hi_c", "lo_c", "apparent_hi_c", "dewpoint_c", "wind_kph"}}
    from the "past" part of a _fetch_one result."""
    def f_to_c(v):
        return (v - 32) * 5 / 9 if v is not None else None

    def at(key, i):
        v = past.get(key)
        return v[i] if v is not None and i < len(v) else None

    out = {}
    for i, ds in enumerate(past.get("dates") or []):
        out[date.fromisoformat(ds)] = {
            "hi_c": f_to_c(at("hi", i)), "lo_c": f_to_c(at("lo", i)),
            "apparent_hi_c": f_to_c(at("apparent_hi", i)),
            "dewpoint_c": f_to_c(at("dewpoint_hi", i)),
            "wind_kph": at("wind_kph", i),
        }
    return out


# Problems that should fail the scheduled run once every forecast has been
# uploaded (see write_health_report and the workflow's last step), and
# warnings that are only reported. {iso: [reason, ...]}
REFRESH_PROBLEMS: dict = {}
REFRESH_WARNINGS: dict = {}
HEALTH_REPORT = _HERE / "api_cache" / "refresh_health.json"


def _problem(iso, reason):
    REFRESH_PROBLEMS.setdefault(iso, []).append(reason)
    log.error("%s: %s", iso.upper(), reason)


def _warning(iso, reason):
    REFRESH_WARNINGS.setdefault(iso, []).append(reason)
    log.warning("%s: %s", iso.upper(), reason)


def write_health_report(isos, path=HEALTH_REPORT):
    """Write the run's problems and warnings, and print them as GitHub
    annotations. Returns the number of grids with a problem."""
    report = {
        "isos": list(isos),
        "problems": {i: REFRESH_PROBLEMS[i] for i in isos if REFRESH_PROBLEMS.get(i)},
        "warnings": {i: REFRESH_WARNINGS[i] for i in isos if REFRESH_WARNINGS.get(i)},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=1))
    for iso, reasons in report["problems"].items():
        for r in reasons:
            print(f"::error title={iso.upper()} forecast::{r}", flush=True)
    for iso, reasons in report["warnings"].items():
        for r in reasons:
            print(f"::warning title={iso.upper()} forecast::{r}", flush=True)
    return len(report["problems"])


def generate_cache(iso, cfg):
    log.info("=== %s: starting ===", iso.upper())

    model = load_load_model(cfg["model_path"])
    if model is None:
        _problem(iso, "no forecast this run: model file not found at %s" % cfg["model_path"])
        return

    locations      = cfg["locations"]
    weighted_avg_fn = cfg["weighted_avg_fn"]

    session = requests.Session()
    session.headers["User-Agent"] = "precache-forecasts/1.0"
    # Open-Meteo rate-limits (429) and times out on GitHub's shared runner
    # IPs often enough that one bad minute used to cost an ISO its whole
    # forecast. Retry with backoff before giving up on a location.
    _retry = Retry(
        total=3, connect=3, read=3, status=3,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=False,  # a long Retry-After would stall the run
    )
    session.mount("https://", HTTPAdapter(max_retries=_retry))

    def _f_to_c(lst):
        return [(v - 32) * 5 / 9 if v is not None else None for v in lst]

    # Load-level correction (see temperature_modeling/level_correction.py):
    # only for the ISOs the walk-forward backtest showed it helps, and
    # LOAD_LEVEL_CORRECTION=0 turns it off everywhere.
    lc_enabled = (iso in level_correction.ENABLED_ISOS
                  and os.environ.get("LOAD_LEVEL_CORRECTION", "1") != "0")
    past_days = level_correction.LOOKBACK_DAYS if lc_enabled else 0
    past_weather: dict = {}

    # GFS temperature fetch
    avg_c, hi_c, lo_c, apparent_hi_c, dewpoint_c, wind_kph = {}, {}, {}, {}, {}, {}
    forecast_dates_strs = None

    log.info("%s: fetching GFS for %d locations ...", iso.upper(), len(locations))
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_fetch_one, loc["label"], loc["lat"], loc["lon"], session,
                            past_days=past_days): loc
                for loc in locations}
        base_results = [fut.result() for fut in as_completed(futs)]
    base_results = [r for r in base_results if r]

    # Weather-model blend (see temperature_modeling/weather_blend.py): one
    # more request per location for the other models; on any failure the
    # location keeps its single-model forecast.
    blend_ids = weather_blend.models() if weather_blend.enabled() else ()
    blend_counts: dict = {}
    if blend_ids and base_results:
        loc_by_label = {loc["label"]: loc for loc in locations}
        with ThreadPoolExecutor(max_workers=4) as pool:
            bfuts = {pool.submit(_fetch_blend, loc_by_label[r["label"]], session, blend_ids): r
                     for r in base_results if r["label"] in loc_by_label}
            extra_by_label = {}
            for fut in as_completed(bfuts):
                extra_by_label[bfuts[fut]["label"]] = fut.result()
        blended = []
        for r in base_results:
            b = weather_blend.blend_location(r, extra_by_label.get(r["label"]))
            blend_counts[r["label"]] = b.pop("blend_models", [])
            blended.append(b)
        base_results = blended
        blend_info = weather_blend.summarise(blend_counts, blend_ids)
        log.info("%s: weather blend %s at %d/%d locations; models per day %s",
                 iso.upper(), ",".join(blend_info["models"]),
                 blend_info["locations_blended"], len(base_results),
                 blend_info["models_per_day"])
    else:
        blend_info = {"models": [weather_blend.BASE_MODEL], "locations_blended": 0}

    for res in base_results:
        label   = res["label"]
        loc_hi  = _f_to_c(res["hi"])
        loc_lo  = _f_to_c(res["lo"])
        loc_avg = [(h + l) / 2 if h and l else None for h, l in zip(loc_hi, loc_lo)]
        avg_c[label] = loc_avg
        hi_c[label]  = loc_hi
        lo_c[label]  = loc_lo
        if res.get("apparent_hi"):
            apparent_hi_c[label] = _f_to_c(res["apparent_hi"])
        if res.get("dewpoint_hi"):
            dewpoint_c[label] = _f_to_c(res["dewpoint_hi"])  # °F → °C
        if res.get("wind_kph"):
            wind_kph[label] = res["wind_kph"]  # already km/h
        if res.get("past"):
            past_weather[label] = _past_weather(res["past"])
        if forecast_dates_strs is None:
            forecast_dates_strs = res["dates"][:15]

    if not avg_c or not forecast_dates_strs:
        _problem(iso, "no forecast this run: no GFS weather data")
        return

    forecast_dates_list = [date.fromisoformat(d) for d in forecast_dates_strs]
    log.info("%s: GFS done — %d dates", iso.upper(), len(forecast_dates_list))

    # GEFS ensemble spread
    gefs_spread_c: dict = {}
    try:
        gefs_spread_c = fetch_gefs_spread(locations, session, forecast_days=len(forecast_dates_list))
        log.info("%s: GEFS spread fetched for %d/%d locations",
                 iso.upper(), len(gefs_spread_c), len(locations))
    except Exception:
        log.exception("%s: GEFS spread fetch failed — using fallback 3°F spread", iso.upper())

    # Official ISO comparison (actual + day-ahead forecast). Fetched here
    # rather than after the forecast because the model's load-autocorrelation
    # features are seeded from these actuals.
    comparison: dict = {"actual": {}, "da_fcst": {}}
    try:
        if lc_enabled:
            # A longer history of actuals for the level factor; trimmed back
            # to the usual 14 days before it goes in the cache.
            comparison = cfg["comparison_fn"](session, lookback_days=level_correction.LOOKBACK_DAYS)
        else:
            comparison = cfg["comparison_fn"](session)
        log.info("%s: comparison fetched — %d actual, %d da_fcst days",
                 iso.upper(), len(comparison.get("actual", {})), len(comparison.get("da_fcst", {})))
    except Exception:
        log.exception("%s: comparison fetch failed", iso.upper())

    # EIA has refused GitHub runners since 2026-12-18; fill any days it didn't
    # return from the grid operator's own published load (iso_actuals.py).
    try:
        from temperature_modeling import iso_actuals
        n_op = iso_actuals.fill_missing_actuals(
            iso, comparison, level_correction.LOOKBACK_DAYS if lc_enabled else 14)
        log.info("%s: %d actual days from the operator's own data (%d in total)",
                 iso.upper(), n_op, len(comparison.get("actual", {})))
    except Exception:
        log.exception("%s: operator actuals fallback failed", iso.upper())

    # Seed the load-autocorrelation lags with the seven actual days ending the
    # day before the forecast window. Without these, load_lag1/load_lag7/
    # rolling7_load all arrive as the 0.0 missing sentinel, and since they are
    # the model's dominant features the day-1 forecast degrades badly (measured
    # on PJM: 14.7% MAPE unseeded vs 1.2% seeded at lead 1).
    #
    # Date-aligned, with gaps left in place as None: _load_lag indexes this
    # list from the end, so collapsing a gap would shift every older day into
    # the wrong lag slot. A None simply falls back to the 0.0 sentinel.
    recent_actual_loads_mw = None
    try:
        actual_gw = comparison.get("actual", {})
        if actual_gw:
            first_day = forecast_dates_list[0]
            seeded = [actual_gw.get((first_day - timedelta(days=k)).isoformat())
                      for k in range(7, 0, -1)]
            if any(v is not None for v in seeded):
                recent_actual_loads_mw = [v * 1000 if v is not None else None for v in seeded]
                log.info("%s: load lags seeded — %d/7 recent actual days",
                         iso.upper(), sum(v is not None for v in seeded))
            else:
                log.warning("%s: no actuals in the 7 days before %s — load lags "
                            "will fall back to the 0.0 sentinel",
                            iso.upper(), first_day.isoformat())
    except Exception:
        log.exception("%s: load-lag seeding failed — falling back to 0.0 sentinel", iso.upper())
    if recent_actual_loads_mw is None:
        _problem(iso, "no recent actual load: none of the 7 days before %s, so the "
                 "forecast ran without its load lags" % forecast_dates_list[0].isoformat())

    # ERA5 hindcast
    era5_session = requests.Session()
    era5_session.headers["User-Agent"] = "precache-forecasts/1.0"
    # get_json only retries 429s, so one TLS handshake or read timeout on
    # archive-api.open-meteo.com dropped the whole ISO to the GFS lag
    # fallback (1-2 ISOs in most runs). Retry timeouts and 5xx briefly;
    # 429 stays with get_json's own policy.
    era5_session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=2, connect=2, read=2, status=2,
        backoff_factor=1,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,  # let get_json report the final status
    )))
    today = date.today()
    era5_avg_hist, recent_avg_f = {}, []

    log.info("%s: fetching ERA5 for %d locations ...", iso.upper(), len(locations))
    # ERA5's default retry policy (get_json, via fetch_era5_daily) can block
    # up to ~33 minutes per location under sustained 429s — fine for a
    # one-off backtest, fatal for a 30-minute scheduled job running 7 ISOs
    # sequentially. This is best-effort data (GFS fallback below covers a
    # total failure), so use a much tighter retry budget, plus a wall-clock
    # ceiling on the whole per-ISO loop as a backstop in case even the
    # tightened per-call budget adds up across many locations.
    era5_loop_deadline = time.time() + 60
    try:
        per_label = {}
        for i, loc in enumerate(locations, 1):
            if time.time() > era5_loop_deadline:
                log.warning("%s: ERA5 hindcast budget exceeded — stopping at %d/%d locations",
                            iso.upper(), i - 1, len(locations))
                break
            log.info("  [%d/%d] %s", i, len(locations), loc["label"])
            per_label[loc["label"]] = fetch_era5_daily(
                Coordinates(loc["lat"], loc["lon"]),
                today - timedelta(days=16), today - timedelta(days=1),
                era5_session,
                retries=2, backoff=8.0,
            )
        era5_avg_hist = per_label
        for lag_d in sorted(today - timedelta(days=k) for k in range(8, 0, -1)):
            c_map = {loc["label"]: per_label[loc["label"]][lag_d]
                     for loc in locations
                     if lag_d in per_label.get(loc["label"], {})}
            if c_map:
                recent_avg_f.append(weighted_avg_fn(c_map))
    except Exception:
        log.exception("%s: ERA5 failed — lags will use GFS fallback", iso.upper())
        recent_avg_f = []

    log.info("%s: ERA5 done — %d recent temps", iso.upper(), len(recent_avg_f))

    # Hindcast series
    hindcast = {}
    if era5_avg_hist:
        try:
            avg_f_hist = {}
            for off in range(16):
                d2 = today - timedelta(days=off + 1)
                c_map = {loc["label"]: era5_avg_hist[loc["label"]][d2]
                         for loc in locations
                         if d2 in era5_avg_hist.get(loc["label"], {})}
                if c_map:
                    avg_f_hist[d2] = weighted_avg_fn(c_map)
            for d2, avg_f in avg_f_hist.items():
                lag1  = avg_f_hist.get(d2 - timedelta(days=1))
                lag2  = avg_f_hist.get(d2 - timedelta(days=2))
                lag7  = avg_f_hist.get(d2 - timedelta(days=7))
                rv    = [avg_f_hist.get(d2 - timedelta(days=k)) for k in range(7)]
                roll7 = sum(v for v in rv if v) / max(sum(1 for v in rv if v), 1)
                feats, _, _ = _build_features(avg_f, avg_f + 5, avg_f - 5, d2, lag1, lag2, lag7, roll7)
                hindcast[d2.isoformat()] = round(model.predict([feats])[0] / 1000, 2)
        except Exception:
            log.exception("%s: hindcast failed", iso.upper())

    # 15-day forecast
    log.info("%s: running predict_with_uncertainty ...", iso.upper())
    load_forecasts = model.predict_with_uncertainty(
        forecast_temps_c=avg_c, forecast_hi_c=hi_c, forecast_lo_c=lo_c,
        gefs_spread_c=gefs_spread_c, forecast_dates=forecast_dates_list,
        recent_avg_temps_f=recent_avg_f if len(recent_avg_f) >= 2 else None,
        locations=locations, weighted_avg_fn=weighted_avg_fn,
        forecast_apparent_hi_c=apparent_hi_c if apparent_hi_c else None,
        forecast_dewpoint_c=dewpoint_c if dewpoint_c else None,
        forecast_wind_kph=wind_kph if wind_kph else None,
        recent_actual_loads_mw=recent_actual_loads_mw,
    )

    # What pushed each forecast day up or down, for the grid agent
    # (temperature_modeling.agent). Taken before the level correction scales
    # the forecast; it reads the forecast and never changes it.
    agent_days = None
    try:
        from temperature_modeling.agent import drivers as agent_drivers
        agent_days = agent_drivers.forecast_days(model, load_forecasts)
    except Exception:
        log.exception("%s: agent drivers failed — forecast unaffected", iso.upper())

    level_info = None
    if lc_enabled:
        try:
            level_info = level_correction.compute_factor(
                model, past_weather, comparison.get("actual", {}),
                locations, weighted_avg_fn, today,
            )
            level_correction.apply_factor(load_forecasts, level_info["factor"])
            log.info("%s: level correction x%.4f from %d days (%s to %s)%s",
                     iso.upper(), level_info["factor"], level_info["days"],
                     level_info["window_start"], level_info["window_end"],
                     " (clamped from %.4f)" % level_info["raw_factor"]
                     if level_info["clamped"] else "")
        except Exception:
            log.exception("%s: level correction failed — forecast left uncorrected", iso.upper())
            level_info = None
        if level_info is None:
            _problem(iso, "skipped its level correction: the calculation failed")
        elif level_info["days"] < level_correction.MIN_DAYS:
            _problem(iso, "skipped its level correction: only %d usable days of actual "
                     "load in %s to %s (needs %d)" % (
                         level_info["days"], level_info["window_start"],
                         level_info["window_end"], level_correction.MIN_DAYS))
        elif level_info["clamped"]:
            _warning(iso, "level correction hit its cap: %.4f clamped to %.4f" % (
                level_info["raw_factor"], level_info["factor"]))
        comparison = level_correction.trim_actuals(comparison, today)

    load_data = [{"date": lf.valid_date.isoformat(),
                  "mean_load_gw": round(lf.mean_load_mw / 1000, 2),
                  "low_load_gw":  round(lf.low_load_mw  / 1000, 2),
                  "high_load_gw": round(lf.high_load_mw / 1000, 2),
                  "avg_temp_f":   round(lf.avg_temp_f, 1) if lf.avg_temp_f else None,
                  "hdd":          round(lf.hdd, 1),
                  "cdd":          round(lf.cdd, 1)}
                 for lf in load_forecasts]
    log.info("%s: forecast done — %d days", iso.upper(), len(load_data))

    # Net load + price
    net_load = fetch_net_load_forecast(iso, forecast_dates_list, session)
    prices   = forecast_prices(iso, load_data)

    # 7-day benchmark from ISO
    bench_data: dict = {}
    try:
        bench_data = cfg["bench_fn"](session)
    except Exception:
        log.exception("%s: bench fetch failed", iso.upper())

    # Model accuracy backtest (reads training JSON; returns {} if not present)
    backtest: dict = {}
    try:
        tp = cfg.get("training_path")
        if tp and Path(tp).exists():
            backtest = run_load_backtest(model, str(tp))
            log.info("%s: backtest done — test MAPE %.1f%%",
                     iso.upper(), backtest.get("mape_test") or 0)
    except Exception:
        log.exception("%s: backtest failed", iso.upper())

    result = {
        "load":              load_data,
        "dates":             forecast_dates_strs,
        "comparison":        comparison,
        cfg["bench_key"]:    bench_data,
        "backtest":          backtest,
        "hindcast":          hindcast,
        "net_load":          net_load,
        "price_forecast":    prices,
    }
    if level_info is not None:
        result["level_correction"] = level_info
    result["weather_blend"] = blend_info

    cfg["cache_file"].parent.mkdir(parents=True, exist_ok=True)
    cfg["cache_file"].write_text(json.dumps(result))
    log.info("%s: cache written to %s", iso.upper(), cfg["cache_file"])

    if agent_days is not None:
        try:
            from datetime import datetime, timezone
            rec = agent_drivers.run_record(
                iso, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                agent_days, level_info, blend_info.get("models"))
            out = _API_CACHE / "agent" / f"{iso}_run.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rec))
            log.info("%s: agent record written to %s", iso.upper(), out)
        except Exception:
            log.exception("%s: agent record failed — forecast unaffected", iso.upper())


if __name__ == "__main__":
    isos_to_run = sys.argv[1:] or list(_ISOS.keys())
    for iso in isos_to_run:
        if iso not in _ISOS:
            log.error("Unknown ISO: %s", iso)
            continue
        try:
            generate_cache(iso, _ISOS[iso])
        except Exception as exc:
            # Keep going so the other grids still get their forecasts.
            log.exception("%s: forecast failed", iso.upper())
            _problem(iso, "no forecast this run: %s: %s" % (type(exc).__name__, str(exc)[:200]))
    n_bad = write_health_report([i for i in isos_to_run if i in _ISOS])
    # Exit 0 so the upload step still runs; the workflow's last step fails
    # the run from the health report.
    log.info("Done. %d grid(s) with a problem.", n_bad)
