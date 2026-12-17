"""
Load-level correction for the live daily load forecast.

The daily models are trained on load that has kept growing since, and tree
models can't follow a trend, so their forecasts run low. This scales every
lead of a forecast by

    factor = sum(actual load) / sum(one-day model prediction)

over the recent days the model was not trained on. Each one-day prediction
uses that day's weather and the actual load of the seven days before it, run
through the model's own predict_with_uncertainty, so it matches how the live
forecast builds its features.

walk_forward_backtest.py tested this with a 28-day window on unseen months.
With the GEFS control run, day 1 MAPE moved from 2.76% to 2.18% for PJM,
2.59% to 2.31% for SPP and 3.33% to 3.03% for NYISO, with smaller gains for
ERCOT and MISO. CAISO was flat and ISO-NE got worse, so those two are left
uncorrected (see ENABLED_ISOS).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional

log = logging.getLogger(__name__)

ENABLED_ISOS = frozenset({"pjm", "ercot", "miso", "nyiso", "spp"})

WINDOW_DAYS = 28      # days of actual vs predicted load in the factor
MIN_DAYS = 7          # fewer usable days than this -> factor 1.0
# EIA-930's latest day is often incomplete, and its daily value is a mean of
# the hours present, so the window ends this many days before today.
END_LAG_DAYS = 2
# A guard against bad data, not a tuning knob. The backtest's factors averaged
# 0.99 to 1.02.
FACTOR_MIN, FACTOR_MAX = 0.90, 1.10

# Days of actual load and past weather needed: the window plus seven days of
# load lags before it, plus the end lag, plus a little slack.
LOOKBACK_DAYS = WINDOW_DAYS + 7 + END_LAG_DAYS + 3


def window_days(today: date) -> List[date]:
    end = today - timedelta(days=END_LAG_DAYS)
    return [end - timedelta(days=k) for k in range(WINDOW_DAYS - 1, -1, -1)]


def compute_factor(
    model,
    past_weather: Dict[str, Dict[date, dict]],
    actual_gw: Dict[str, float],
    locations: list,
    weighted_avg_fn: Callable[[Dict[str, float]], float],
    today: date,
) -> dict:
    """
    Level factor from recent actual load and the model's one-day predictions.

    past_weather: {location label: {date: {"hi_c", "lo_c", "apparent_hi_c",
                   "dewpoint_c", "wind_kph"}}}, observed or analysed weather.
    actual_gw:    {ISO date string: daily mean load in GW}, as returned by the
                  ISO's official comparison fetch.

    Returns {"factor", "days", "window_start", "window_end", "clamped",
    "raw_factor"}. factor is 1.0 when fewer than MIN_DAYS days are usable.
    """
    def actual_mw(d: date) -> Optional[float]:
        v = actual_gw.get(d.isoformat())
        return v * 1000 if v is not None else None

    def day_values(d: date, key: str) -> Dict[str, float]:
        out = {}
        for loc in locations:
            rec = past_weather.get(loc["label"], {}).get(d)
            if rec and rec.get(key) is not None:
                out[loc["label"]] = rec[key]
        return out

    avg_f_cache: Dict[date, Optional[float]] = {}

    def avg_f(d: date) -> Optional[float]:
        if d not in avg_f_cache:
            hi, lo = day_values(d, "hi_c"), day_values(d, "lo_c")
            c_map = {k: (hi[k] + lo[k]) / 2 for k in hi if k in lo}
            avg_f_cache[d] = weighted_avg_fn(c_map) if c_map else None
        return avg_f_cache[d]

    days = window_days(today)
    used, act_sum, pred_sum = [], 0.0, 0.0
    for d in days:
        act = actual_mw(d)
        lags = [actual_mw(d - timedelta(days=k)) for k in range(7, 0, -1)]
        # Same rule as the backtest: the day and its 1- and 7-day load lags
        # must be known.
        if act is None or lags[0] is None or lags[-1] is None:
            continue
        hi, lo = day_values(d, "hi_c"), day_values(d, "lo_c")
        avg_c = {k: (hi[k] + lo[k]) / 2 for k in hi if k in lo}
        if not avg_c:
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
            log.exception("level correction: one-day prediction failed for %s", d)
            continue
        if not fc:
            continue
        used.append(d)
        act_sum += act
        pred_sum += fc[0].mean_load_mw

    result = {
        "factor": 1.0, "raw_factor": None, "clamped": False, "days": len(used),
        "window_start": days[0].isoformat(), "window_end": days[-1].isoformat(),
    }
    if len(used) < MIN_DAYS or pred_sum <= 0:
        return result
    raw = act_sum / pred_sum
    factor = min(max(raw, FACTOR_MIN), FACTOR_MAX)
    result.update(factor=factor, raw_factor=raw, clamped=factor != raw)
    return result


def apply_factor(load_forecasts: list, factor: float) -> list:
    """Scale mean, low and high load of each LoadForecast in place."""
    if factor == 1.0:
        return load_forecasts
    for lf in load_forecasts:
        lf.mean_load_mw *= factor
        lf.low_load_mw *= factor
        lf.high_load_mw *= factor
    return load_forecasts


def trim_actuals(comparison: dict, today: date, days: int = 14) -> dict:
    """The comparison as the dashboard has always had it: actuals for the last
    `days` days only, so fetching a longer history for the factor doesn't
    change what the dashboard shows."""
    start = (today - timedelta(days=days)).isoformat()
    out = dict(comparison)
    out["actual"] = {k: v for k, v in comparison.get("actual", {}).items() if k >= start}
    return out
