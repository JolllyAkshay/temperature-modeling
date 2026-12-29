"""
What pushed a load forecast up or down, in MW.

The load models are XGBoost, and XGBoost gives exact per-feature
contributions (Tree SHAP) that add up to the prediction. Each grid's model
uses the same 34 features (pjm_load._build_features), so they group the same
way everywhere. The groups follow the dashboard's explainability panel, with
plainer names.

Two kinds of record:

  forecast days  one per forecast day of a refresh: the weather it was built
                 from and the drivers of the model's raw prediction, before the
                 level correction scales it
  observed days  one per past day: the actual load, the model's prediction
                 from that day's observed weather and actual recent load, and
                 its drivers. explain_change compares two of these.

Nothing here changes a forecast. Every function returns plain dicts that
json.dumps can write.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Callable, Dict, Iterable, List, Optional

log = logging.getLogger(__name__)

# Feature index ranges from pjm_load._build_features (34 features).
GROUPS: Dict[str, List[int]] = {
    "temperature":        [0, 1, 2, 3, 4, 5, 6],
    "season":             [7, 8],
    "calendar":           [9, 10, 11, 12, 13, 14, 15, 16, 21, 22],
    "recent_temperature": [17, 18, 19, 20, 23, 24, 25, 26],
    "humidity_wind":      [27, 28, 29, 30],
    "recent_load":        [31, 32, 33],
}
GROUP_LABELS = {
    "temperature": "Temperature that day",
    "season": "Time of year",
    "calendar": "Day of week and holidays",
    "recent_temperature": "Temperature of the days before",
    "humidity_wind": "Humidity and wind",
    "recent_load": "Load of the days before",
}
N_FEATURES = 34


def group_contributions(model, features: list) -> Optional[dict]:
    """{"base_mw", "drivers": {group: MW}, "raw_mw"} for one feature vector,
    or None when the model can't explain it. raw_mw = base + sum(drivers)."""
    if not features or len(features) != N_FEATURES:
        return None
    contribs = model.explain_prediction(list(features))
    if not contribs or len(contribs) != N_FEATURES + 1:
        return None
    drivers = {g: round(sum(contribs[i] for i in idx), 1) for g, idx in GROUPS.items()}
    base = round(contribs[-1], 1)
    return {"base_mw": base, "drivers": drivers,
            "raw_mw": round(base + sum(drivers.values()), 1)}


def forecast_days(model, load_forecasts: Iterable) -> List[dict]:
    """One record per forecast day, from LoadForecast objects that carry
    .features and .inputs. Call it before the level correction scales the
    forecasts; mean_raw_mw is the model's own number."""
    out = []
    for lf in load_forecasts:
        feats = getattr(lf, "features", None)
        rec = {
            "date": lf.valid_date.isoformat(),
            "lead_days": lf.lead_days,
            "mean_raw_mw": round(float(lf.mean_load_mw), 1),
            "weather": getattr(lf, "inputs", None) or {"avg_f": round(lf.avg_temp_f, 1)},
        }
        try:
            g = group_contributions(model, feats) if feats else None
        except Exception:
            log.exception("drivers failed for %s", lf.valid_date)
            g = None
        if g:
            rec.update(g)
        out.append(rec)
    return out


def run_record(iso: str, issued_at: str, days: List[dict],
               level_info: Optional[dict], blend_models: Optional[list]) -> dict:
    """The record saved for one refresh of one grid. mean_mw is the published
    forecast (raw x level factor); level_mw is what the factor added."""
    factor = (level_info or {}).get("factor") or 1.0
    for d in days:
        pub = d["mean_raw_mw"] * factor
        d["mean_mw"] = round(pub, 1)
        d["level_mw"] = round(pub - d["mean_raw_mw"], 1)
    return {
        "iso": iso, "issued_at": issued_at,
        "level_factor": round(factor, 4),
        "level_days": (level_info or {}).get("days"),
        "weather_models": blend_models or [],
        "days": days,
    }


def observed_days(model, past_weather: Dict[str, Dict[date, dict]],
                  actual_gw: Dict[str, float], locations: list,
                  weighted_avg_fn: Callable[[Dict[str, float]], float],
                  days: Iterable[date]) -> List[dict]:
    """
    One record per past day with observed weather: actual load, and the
    model's one-day prediction from that day's weather and the actual load of
    the seven days before, with its drivers. Same set-up as
    level_correction.compute_factor, so it matches the live forecast's
    features. Days without weather or actual load are left out.

    past_weather: {location label: {date: {"hi_c", "lo_c", "apparent_hi_c",
                  "dewpoint_c", "wind_kph"}}}
    actual_gw:    {ISO date string: daily mean load in GW}
    """
    def actual_mw(d):
        v = actual_gw.get(d.isoformat())
        return v * 1000 if v is not None else None

    def day_values(d, key):
        out = {}
        for loc in locations:
            rec = past_weather.get(loc["label"], {}).get(d)
            if rec and rec.get(key) is not None:
                out[loc["label"]] = rec[key]
        return out

    cache: Dict[date, Optional[float]] = {}

    def avg_f(d):
        if d not in cache:
            hi, lo = day_values(d, "hi_c"), day_values(d, "lo_c")
            c = {k: (hi[k] + lo[k]) / 2 for k in hi if k in lo}
            cache[d] = weighted_avg_fn(c) if c else None
        return cache[d]

    out = []
    for d in days:
        act = actual_mw(d)
        lags = [actual_mw(d - timedelta(days=k)) for k in range(7, 0, -1)]
        hi, lo = day_values(d, "hi_c"), day_values(d, "lo_c")
        avg_c = {k: (hi[k] + lo[k]) / 2 for k in hi if k in lo}
        if act is None or not avg_c or lags[-1] is None:
            continue

        def one(key):
            vals = day_values(d, key)
            return {k: [v] for k, v in vals.items()} or None

        try:
            fc = model.predict_with_uncertainty(
                forecast_temps_c={k: [v] for k, v in avg_c.items()},
                forecast_hi_c={k: [v] for k, v in hi.items()},
                forecast_lo_c={k: [v] for k, v in lo.items()},
                gefs_spread_c={},
                forecast_dates=[d],
                recent_avg_temps_f=[avg_f(d - timedelta(days=k)) for k in range(7, 0, -1)],
                locations=locations,
                weighted_avg_fn=weighted_avg_fn,
                forecast_apparent_hi_c=one("apparent_hi_c"),
                forecast_dewpoint_c=one("dewpoint_c"),
                forecast_wind_kph=one("wind_kph"),
                recent_actual_loads_mw=lags,
            )
        except Exception:
            log.exception("observed day %s: prediction failed", d)
            continue
        if not fc:
            continue
        lf = fc[0]
        rec = {
            "date": d.isoformat(),
            "actual_mw": round(act, 1),
            "predicted_mw": round(float(lf.mean_load_mw), 1),
            "weather": getattr(lf, "inputs", None) or {"avg_f": round(lf.avg_temp_f, 1)},
        }
        g = group_contributions(model, getattr(lf, "features", None))
        if g:
            rec.update(g)
        out.append(rec)
    return out
