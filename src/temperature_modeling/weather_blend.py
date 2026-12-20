"""
Blend several weather models into the daily forecast the load models read.

The live forecast used to take one weather model: Open-Meteo's ``best_match``,
which over the US is NOAA's GFS (with HRRR for the first two days). Grid
operators blend several weather sources instead (ERCOT averages GFS, GEFS,
ECMWF and NAM; PJM blends three vendors), because the average of independent
forecasts is reliably closer to what happens than any one of them.

This module adds the other models on top of the existing ``best_match`` fetch:

* one extra Open-Meteo request per location asks for ``BLEND_MODELS`` with the
  same daily variables, 15 days, no past days (past days stay single-model, so
  the level correction keeps reading the same weather it was built on);
* each day and variable is the weighted mean of every model that has a value
  for it, ``best_match`` included. A model that stops short of 15 days simply
  drops out of the later days, and the weights renormalise over the rest;
* if the extra request fails (rate limit, outage, a renamed model), the
  location keeps its ``best_match`` forecast unchanged, so the blend can make
  a forecast better but never makes the refresh fail.

Some models are served only by Open-Meteo's ensemble API, as the mean of
their members: Google DeepMind's WeatherNext 2 (``ENSEMBLE_MEAN_MODELS``).
They come in a second extra request, with only the daily variables they have
(highs, lows and wind; no dew point or apparent temperature), so a missing
variable is simply left to the other models. Either extra request can fail on
its own without taking the other down. ``BLEND_BIAS_F`` removes a model's
average offset before it is averaged in: WeatherNext 2 runs in 6-hour steps,
so its daily highs come out lower than the models with hourly steps.

``WEATHER_BLEND=0`` turns it off. ``WEATHER_BLEND_MODELS`` (comma separated)
overrides the model list for a run.

Models and weights below were chosen by ``backtest_weather_blend.py`` on the
first half of each grid's test window and checked on the second half; see
``results/weather_blend/`` on the PR branch that introduced this file.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

log = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"

# The model the base request already returns (no ``models`` parameter).
BASE_MODEL = "best_match"

# Extra models, by Open-Meteo id, from the Dec 20, 2026 backtests: the models
# whose archive covers leads 1 to 7. In the live forecast API ECMWF IFS runs
# 14 days, AIFS 15, GEM 9 and WeatherNext 2 14 (highs and lows), so later
# days blend fewer models.
BLEND_MODELS: tuple = ("ecmwf_ifs025", "ecmwf_aifs025_single", "gem_seamless",
                       "google_weathernext2_ensemble_mean")

# Relative weights: 1 / mean squared temperature error over the first half of
# every grid's backtest window, all grids and leads 1-7 pooled; scored on the
# second half. A model not listed gets 1.0.
BLEND_WEIGHTS: Dict[str, float] = {
    "best_match": 0.798,
    "ecmwf_ifs025": 1.267,
    "ecmwf_aifs025_single": 1.225,
    "gem_seamless": 0.71,
    # Added Dec 20, 2026 at 1.0 next to the weights above, which were kept
    # (backtest_weathernext2.py, Jun 7 to Dec 13: refitting all five did no
    # better). See results/weathernext2/.
    "google_weathernext2_ensemble_mean": 1.0,
}

# Models only the ensemble API serves, as an ensemble mean. WeatherNext 2's
# mean has highs and lows for 14 days and wind for 15 (probe, Dec 20, 2026).
ENSEMBLE_MEAN_MODELS: tuple = ("google_weathernext2_ensemble_mean",)
ENSEMBLE_KEYS = ("hi", "lo", "wind_kph")

# Average error (model minus ERA5, deg F) by variable, subtracted from that
# model's values before blending. Fitted with the weights.
# WeatherNext 2, Jun 7 to Sep 6, 2026, all grids and leads 1-7: highs 2.25 F
# low, lows 0.71 F high.
BLEND_BIAS_F: Dict[str, Dict[str, float]] = {
    "google_weathernext2_ensemble_mean": {"hi": -2.25, "lo": 0.71},
}

# Daily variables, in the same units precache_forecasts._fetch_one asks for
# (temperature_unit=fahrenheit; wind stays km/h). Keys are the names
# _fetch_one returns them under.
DAILY_VARS = {
    "hi": "temperature_2m_max",
    "lo": "temperature_2m_min",
    "apparent_hi": "apparent_temperature_max",
    "dewpoint_hi": "dew_point_2m_max",
    "wind_kph": "wind_speed_10m_max",
}


def enabled() -> bool:
    return os.environ.get("WEATHER_BLEND", "1") != "0"


def models() -> tuple:
    raw = os.environ.get("WEATHER_BLEND_MODELS")
    if raw is None:
        return tuple(BLEND_MODELS)
    return tuple(m.strip() for m in raw.split(",") if m.strip())


def _get_daily(url, lat, lon, session, model_ids, keys, forecast_days, timeout):
    params = {
        "latitude": lat, "longitude": lon,
        "daily": ",".join(DAILY_VARS[k] for k in keys),
        "models": ",".join(model_ids),
        "forecast_days": forecast_days,
        "temperature_unit": "fahrenheit",
        "timezone": "auto",
    }
    r = session.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return parse_multi_model(r.json().get("daily") or {}, model_ids)


def merge_extra(parts: Sequence[Optional[dict]]) -> Optional[dict]:
    """Put several ``parse_multi_model`` results on the first one's dates."""
    parts = [p for p in parts if p and p.get("models")]
    if not parts:
        return None
    dates = list(parts[0]["dates"])
    out = {"dates": dates, "models": {}}
    for p in parts:
        idx = {d: i for i, d in enumerate(p["dates"])}
        for m, series in p["models"].items():
            out["models"][m] = {
                k: [vals[idx[d]] if d in idx and idx[d] < len(vals) else None for d in dates]
                for k, vals in series.items()}
    return out


def fetch_models(lat: float, lon: float, session, model_ids: Sequence[str],
                 forecast_days: int = 15, timeout: int = 30) -> Optional[dict]:
    """Daily forecasts from several models for one location.

    Returns ``{"dates": [...], "models": {model: {key: [values]}}}`` with keys
    as in ``DAILY_VARS``, or None if nothing came back. A model with no data
    at all is left out. Ensemble-mean models go to the ensemble API in their
    own request; if one request fails the other's models are still returned,
    and only if every request fails is the first error raised.
    """
    if not model_ids:
        return None
    ens = [m for m in model_ids if m in ENSEMBLE_MEAN_MODELS]
    det = [m for m in model_ids if m not in ENSEMBLE_MEAN_MODELS]
    parts, errors = [], []
    for url, ids, keys in ((FORECAST_URL, det, tuple(DAILY_VARS)),
                           (ENSEMBLE_URL, ens, ENSEMBLE_KEYS)):
        if not ids:
            continue
        try:
            parts.append(_get_daily(url, lat, lon, session, ids, keys, forecast_days, timeout))
        except Exception as exc:  # noqa: BLE001 - one source failing must not sink the other
            log.warning("Weather blend request for %s failed: %s", ",".join(ids), exc)
            errors.append(exc)
    if errors and len(errors) == len([x for x in (det, ens) if x]):
        raise errors[0]
    return merge_extra(parts)


def parse_multi_model(daily: Mapping, model_ids: Sequence[str]) -> Optional[dict]:
    """Split Open-Meteo's ``daily`` block into one dict per model.

    With several models, Open-Meteo suffixes every variable with the model id
    (``temperature_2m_max_ecmwf_ifs025``); with one model it may not, so an
    unsuffixed key is read as the single requested model.
    """
    dates = list(daily.get("time") or [])
    if not dates:
        return None
    out: Dict[str, Dict[str, list]] = {}
    for m in model_ids:
        series = {}
        for key, var in DAILY_VARS.items():
            vals = daily.get("%s_%s" % (var, m))
            if vals is None and len(model_ids) == 1:
                vals = daily.get(var)
            if vals is not None:
                series[key] = list(vals)
        if any(v is not None for vals in series.values() for v in vals):
            out[m] = series
    return {"dates": dates, "models": out} if out else None


def weighted_mean(values: Iterable[Optional[float]],
                  weights: Iterable[float]) -> Optional[float]:
    num = den = 0.0
    for v, w in zip(values, weights):
        if v is None or w <= 0:
            continue
        num += v * w
        den += w
    return num / den if den > 0 else None


def blend_location(base: dict, extra: Optional[dict],
                   weights: Optional[Mapping[str, float]] = None,
                   bias_f: Optional[Mapping[str, Mapping[str, float]]] = None) -> dict:
    """Blend one location's ``_fetch_one`` result with the extra models.

    ``base`` is left untouched; a new dict of the same shape is returned, with
    ``"blend_models"`` listing, per forecast day, how many models went in.
    Days are matched by date, so the two requests needn't line up exactly.
    """
    out = dict(base)
    if not extra or not extra.get("models"):
        out["blend_models"] = [1 if base.get("hi") and h is not None else 0
                               for h in (base.get("hi") or [])]
        return out
    w = dict(BLEND_WEIGHTS)
    if weights:
        w.update(weights)
    bias = BLEND_BIAS_F if bias_f is None else bias_f

    idx = {d: i for i, d in enumerate(extra["dates"])}
    names = [BASE_MODEL] + list(extra["models"])
    model_w = [w.get(n, 1.0) for n in names]

    counts = []
    for key in DAILY_VARS:
        base_vals = base.get(key)
        if base_vals is None:
            continue
        blended = []
        for i, d in enumerate(base["dates"]):
            j = idx.get(d)
            vals = [base_vals[i] if i < len(base_vals) else None]
            for m in extra["models"]:
                series = extra["models"][m].get(key)
                v = (series[j] if series is not None and j is not None
                     and j < len(series) else None)
                if v is not None:
                    v -= (bias.get(m) or {}).get(key, 0.0)
                vals.append(v)
            blended.append(weighted_mean(vals, model_w))
            if key == "hi":
                counts.append(sum(1 for v, wt in zip(vals, model_w)
                                  if v is not None and wt > 0))
        out[key] = blended
    out["blend_models"] = counts
    return out


def summarise(blend_counts: Mapping[str, List[int]], model_ids: Sequence[str]) -> dict:
    """Per-day model counts averaged over locations, for the forecast cache."""
    if not blend_counts:
        return {"models": [BASE_MODEL], "locations_blended": 0}
    n_days = max(len(v) for v in blend_counts.values())
    per_day = []
    for i in range(n_days):
        cs = [v[i] for v in blend_counts.values() if i < len(v)]
        per_day.append(round(sum(cs) / len(cs), 2) if cs else 0)
    return {
        "models": [BASE_MODEL] + list(model_ids),
        "weights": {m: BLEND_WEIGHTS.get(m, 1.0) for m in [BASE_MODEL] + list(model_ids)},
        "bias_f": {m: dict(b) for m, b in BLEND_BIAS_F.items() if m in model_ids},
        "locations_blended": sum(1 for v in blend_counts.values() if any(c > 1 for c in v)),
        "locations": len(blend_counts),
        "models_per_day": per_day,
    }
