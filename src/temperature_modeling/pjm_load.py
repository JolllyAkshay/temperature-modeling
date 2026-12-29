"""
PJM electricity load forecasting from temperature projections.

Improvements over v1:
  - Federal holidays flag (us holidays library)
  - Day-of-week one-hot (7 levels, not just weekend/weekday)
  - Lagged temperature features (T-1, T-2)
  - Separate daily high / low in addition to avg (better HDD/CDD split)
"""

import calendar
import logging
import math
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import requests

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Named constants — avoids magic numbers scattered through the codebase
# ---------------------------------------------------------------------------
HDD_CDD_BASE_F: float = 65.0   # standard base temperature for HDD/CDD calculation
UNCERTAINTY_Z:  float = 1.645  # z-score for 90% confidence interval (5th/95th pct)
N_FEATURES:     int   = 34     # total feature vector length expected by the model

try:
    import holidays as _holidays_lib
    _US_HOLIDAYS = _holidays_lib.US()
except ImportError:
    _US_HOLIDAYS = None

from ._era5 import ERA5_ARCHIVE_URL, _CACHE_DIR, _cache_load, _cache_save, get_json
from .models import Coordinates, LoadForecast, LoadObservation
from .pjm import PJM_LOAD_LOCATIONS

# ---------------------------------------------------------------------------
# EIA API
# ---------------------------------------------------------------------------

_EIA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
_EIA_KEY  = os.environ.get("EIA_API_KEY", "DEMO_KEY")

_PJM_DATAMINER_URL = "https://api.pjm.com/api/v1"
_PJM_DATAMINER_KEY = os.environ.get("PJM_API_KEY", "")

_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "api_cache", "pjm_load_model.pkl"
)

_PJM_7DAY_CACHE = os.path.join(
    os.path.dirname(__file__), "..", "..", "api_cache", "pjm_7day_cache.json"
)


# ---------------------------------------------------------------------------
# EIA load fetch (unchanged from v1)
# ---------------------------------------------------------------------------

def fetch_pjm_load_daily(
    start: date,
    end: date,
    session: requests.Session,
) -> Dict[date, float]:
    """Fetch PJM RTO hourly demand from EIA and aggregate to daily mean (MW)."""
    all_rows: list = []
    offset = 0
    page_size = 5000

    while True:
        params = {
            "api_key":              _EIA_KEY,
            "frequency":            "hourly",
            "data[0]":              "value",
            "facets[respondent][]": "PJM",
            "facets[type][]":       "D",
            "start":                start.strftime("%Y-%m-%dT00"),
            "end":                  end.strftime("%Y-%m-%dT23"),
            "length":               page_size,
            "offset":               offset,
            "sort[0][column]":      "period",
            "sort[0][direction]":   "asc",
        }
        cached = _cache_load(_EIA_URL, params)
        if cached is not None:
            data = cached
        else:
            for attempt in range(5):
                try:
                    r = session.get(_EIA_URL, params=params, timeout=30)
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception as exc:
                    if attempt == 4:
                        raise RuntimeError(f"EIA fetch failed: {exc}") from exc
                    time.sleep(10 * (attempt + 1))
            _cache_save(_EIA_URL, params, data)

        rows = data.get("response", {}).get("data", [])
        all_rows.extend(rows)
        total = int(data.get("response", {}).get("total", 0))
        offset += page_size
        if offset >= total:
            break

    daily: Dict[date, list] = {}
    for row in all_rows:
        period = row.get("period", "")
        val    = row.get("value")
        if val is None:
            continue
        try:
            d = date.fromisoformat(period[:10])
            daily.setdefault(d, []).append(float(val))
        except (ValueError, TypeError):
            continue

    result: Dict[date, float] = {}
    for d, vals in daily.items():
        if not vals:
            continue
        # Robust aggregation: filter EIA data glitches (e.g., 171M MW on 2021-10-19)
        # before averaging. Use median as a reference; discard any hour > 10× median.
        vals_sorted = sorted(vals)
        n = len(vals_sorted)
        median = vals_sorted[n // 2] if n % 2 else (vals_sorted[n//2-1] + vals_sorted[n//2]) / 2
        clean = [v for v in vals if v <= median * 10]
        result[d] = sum(clean) / len(clean) if clean else median
    return result


# ---------------------------------------------------------------------------
# ERA5 daily max / min fetch
# ---------------------------------------------------------------------------

def fetch_era5_daily_hi_lo(
    coords: Coordinates,
    start: date,
    end: date,
    session: requests.Session,
) -> Dict[date, Tuple]:
    """
    Fetch daily max/min 2m temperature, apparent temperature, dewpoint, and wind from ERA5.
    Returns {date: (max_c, min_c, apparent_max_c, dewpoint_max_c, wind_speed_ms)}.
    Values at index ≥ 2 may be None if the archive does not return them.
    """
    params = {
        "latitude":   coords.lat,
        "longitude":  coords.lon,
        "daily":      ("temperature_2m_max,temperature_2m_min,"
                       "apparent_temperature_max,"
                       "dew_point_2m_max,"
                       "wind_speed_10m_max"),
        "start_date": start.isoformat(),
        "end_date":   end.isoformat(),
        "timezone":   "UTC",
    }
    data = get_json(ERA5_ARCHIVE_URL, params, session, label="ERA5 daily hi/lo")
    daily = data.get("daily", {})
    dates   = daily.get("time", [])
    maxes   = daily.get("temperature_2m_max", [])
    mins    = daily.get("temperature_2m_min", [])
    app_mx  = daily.get("apparent_temperature_max", [None] * len(dates))
    dew_mx  = daily.get("dew_point_2m_max",         [None] * len(dates))
    wind_mx = daily.get("wind_speed_10m_max",        [None] * len(dates))
    result = {}
    for d_str, mx, mn, ap, dw, ws in zip(dates, maxes, mins, app_mx, dew_mx, wind_mx):
        if mx is not None and mn is not None:
            result[date.fromisoformat(d_str)] = (
                float(mx),
                float(mn),
                float(ap) if ap is not None else None,
                float(dw) if dw is not None else None,   # dewpoint max (°C)
                float(ws) if ws is not None else None,   # wind speed max (km/h)
            )
    return result


# ---------------------------------------------------------------------------
# GEFS ensemble spread
# ---------------------------------------------------------------------------

_GEFS_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"


def fetch_gefs_spread(
    locations: List[Dict],
    session: requests.Session,
    forecast_days: int = 15,
) -> Dict[str, List[Optional[float]]]:
    """
    Fetch GEFS ensemble temperature spread (σ in °C) per location per day.

    Calls Open-Meteo's free ensemble API (gfs_seamless, 30 perturbed members)
    and returns the per-day standard deviation across members for each location.
    Used as gefs_spread_c in predict_with_uncertainty to produce statistically
    grounded 90 % confidence bands instead of the hardcoded 3 °F fallback.

    Returns {label: [σ_day0, σ_day1, ...]}.  Values may be None on API error.
    """
    def _fetch_loc(loc: Dict):
        try:
            r = session.get(
                _GEFS_ENSEMBLE_URL,
                params={
                    "latitude":    loc["lat"],
                    "longitude":   loc["lon"],
                    "models":      "gfs_seamless",
                    "daily":       "temperature_2m_max",
                    "forecast_days": forecast_days,
                    "timezone":    "auto",
                },
                timeout=20,
            )
            r.raise_for_status()
            daily = r.json().get("daily", {})
            member_arrays = [v for k, v in daily.items()
                             if k.startswith("temperature_2m_max_member")]
            if not member_arrays:
                return loc["label"], None
            n_days = len(member_arrays[0])
            spreads: List[Optional[float]] = []
            for i in range(n_days):
                vals = [arr[i] for arr in member_arrays
                        if i < len(arr) and arr[i] is not None]
                if len(vals) < 2:
                    spreads.append(None)
                    continue
                mean = sum(vals) / len(vals)
                var  = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                spreads.append(math.sqrt(var))
            return loc["label"], spreads
        except Exception as exc:
            log.warning("GEFS spread fetch failed for %s: %s", loc.get("label"), exc)
            return loc["label"], None

    result: Dict[str, List[Optional[float]]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_fetch_loc, loc): loc for loc in locations}
        for fut in as_completed(futs):
            label, spreads = fut.result()
            if spreads is not None:
                result[label] = spreads
    return result


# ---------------------------------------------------------------------------
# HDD / CDD helpers
# ---------------------------------------------------------------------------

def compute_hdd_cdd(avg_temp_f: float, base_f: float = HDD_CDD_BASE_F) -> Tuple[float, float]:
    return max(0.0, base_f - avg_temp_f), max(0.0, avg_temp_f - base_f)


def _c_to_f(c: float) -> float:
    return c * 9 / 5 + 32


def weighted_avg_temp_f(temps_c_by_label: Dict[str, float]) -> float:
    total_w = total_wt = 0.0
    for loc in PJM_LOAD_LOCATIONS:
        label = loc["label"]
        if label not in temps_c_by_label:
            continue
        w = loc["weight"]
        total_wt += w * _c_to_f(temps_c_by_label[label])
        total_w  += w
    if total_w == 0:
        raise ValueError("No PJM location temperatures available")
    return total_wt / total_w


def _is_us_holiday(d: date) -> bool:
    if _US_HOLIDAYS is None:
        return False
    return d in _US_HOLIDAYS


def _is_bridge_day(d: date) -> bool:
    """Day immediately before or after a US federal holiday (not itself a holiday)."""
    return (not _is_us_holiday(d)) and (
        _is_us_holiday(d - timedelta(days=1)) or _is_us_holiday(d + timedelta(days=1))
    )


def _is_holiday_week(d: date) -> bool:
    """Christmas week (Dec 24-31), Thanksgiving week, and Easter week."""
    # Christmas/New Year's week
    if d.month == 12 and d.day >= 24:
        return True
    if d.month == 1 and d.day == 1:
        return True
    # Thanksgiving week: Mon–Sun of the week containing the 4th Thursday of November
    nov1 = date(d.year, 11, 1)
    first_thu = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)
    fourth_thu = first_thu + timedelta(weeks=3)
    t_week_start = fourth_thu - timedelta(days=fourth_thu.weekday())
    if t_week_start <= d <= t_week_start + timedelta(days=6):
        return True
    # Easter week: Mon–Sun of the week containing Easter Sunday
    try:
        from dateutil.easter import easter as _easter
        easter_sun = _easter(d.year)
        e_week_start = easter_sun - timedelta(days=easter_sun.weekday())
        if e_week_start <= d <= e_week_start + timedelta(days=6):
            return True
    except ImportError:
        pass
    return False


# ---------------------------------------------------------------------------
# Training data assembly
# ---------------------------------------------------------------------------

def build_load_training_data(
    load_daily: Dict[date, float],
    era5_avg_by_label:  Dict[str, Dict[date, float]],
    era5_hi_by_label:   Dict[str, Dict[date, Tuple[float, float]]],  # {label: {date: (max_c, min_c)}}
) -> List[LoadObservation]:
    """
    Join PJM daily load with population-weighted temperature features from ERA5.
    Includes hi/lo split, holidays, day-of-week, and T-1/T-2 lag features.
    """
    sorted_dates = sorted(load_daily.keys())
    avg_f_by_date:       Dict[date, float] = {}
    hi_f_by_date:        Dict[date, float] = {}
    lo_f_by_date:        Dict[date, float] = {}
    apparent_hi_by_date: Dict[date, float] = {}
    dewpoint_hi_by_date: Dict[date, float] = {}
    wind_speed_by_date:  Dict[date, float] = {}

    for d in sorted_dates:
        # Weighted avg
        avg_c = {
            loc["label"]: era5_avg_by_label.get(loc["label"], {}).get(d)
            for loc in PJM_LOAD_LOCATIONS
            if era5_avg_by_label.get(loc["label"], {}).get(d) is not None
        }
        if not avg_c:
            continue
        avg_f_by_date[d] = weighted_avg_temp_f(avg_c)

        # Weighted hi / lo / apparent_hi / dewpoint / wind
        hi_c = {}
        lo_c = {}
        ap_c = {}
        dew_c: Dict[str, float] = {}
        wind_kph: Dict[str, float] = {}
        for loc in PJM_LOAD_LOCATIONS:
            label = loc["label"]
            pair  = era5_hi_by_label.get(label, {}).get(d)
            if pair is not None:
                hi_c[label] = pair[0]
                lo_c[label] = pair[1]
                if len(pair) > 2 and pair[2] is not None:
                    ap_c[label] = pair[2]
                if len(pair) > 3 and pair[3] is not None:
                    dew_c[label] = pair[3]
                if len(pair) > 4 and pair[4] is not None:
                    wind_kph[label] = pair[4]
        if hi_c:
            hi_f_by_date[d] = weighted_avg_temp_f(hi_c)
        if lo_c:
            lo_f_by_date[d] = weighted_avg_temp_f(lo_c)
        if ap_c:
            apparent_hi_by_date[d] = weighted_avg_temp_f(ap_c)
        if dew_c:
            dewpoint_hi_by_date[d] = weighted_avg_temp_f(dew_c)  # °C → °F via weighted_avg_temp_f
        if wind_kph:
            total_w = sum(loc["weight"] for loc in PJM_LOAD_LOCATIONS if loc["label"] in wind_kph)
            avg_kph = sum(loc["weight"] * wind_kph[loc["label"]]
                          for loc in PJM_LOAD_LOCATIONS if loc["label"] in wind_kph) / total_w
            wind_speed_by_date[d] = avg_kph * 0.621371  # km/h → mph

    obs = []
    dates_with_avg = sorted(avg_f_by_date.keys())
    for i, d in enumerate(dates_with_avg):
        load_mw = load_daily.get(d)
        if load_mw is None:
            continue
        avg_f = avg_f_by_date[d]
        hi_f  = hi_f_by_date.get(d, avg_f + 5)   # fallback: avg + typical diurnal swing
        lo_f  = lo_f_by_date.get(d, avg_f - 5)
        hdd, cdd = compute_hdd_cdd(avg_f)

        lag1_f = avg_f_by_date.get(d - timedelta(days=1))
        lag2_f = avg_f_by_date.get(d - timedelta(days=2))
        lag7_f = avg_f_by_date.get(d - timedelta(days=7))

        roll7_vals = [avg_f_by_date.get(d - timedelta(days=k)) for k in range(7)]
        roll7_vals = [v for v in roll7_vals if v is not None]
        rolling7_f = sum(roll7_vals) / len(roll7_vals) if roll7_vals else None

        # Load autocorrelation lags
        load_lag1 = load_daily.get(d - timedelta(days=1))
        load_lag7 = load_daily.get(d - timedelta(days=7))
        ll_vals = [load_daily.get(d - timedelta(days=k)) for k in range(1, 8)]
        ll_vals = [v for v in ll_vals if v is not None]
        rolling7_load = sum(ll_vals) / len(ll_vals) if ll_vals else None

        obs.append(LoadObservation(
            date=d,
            hdd=hdd, cdd=cdd,
            avg_temp_f=avg_f,
            hi_temp_f=hi_f,
            lo_temp_f=lo_f,
            actual_load_mw=load_mw,
            is_weekend=d.weekday() >= 5,
            day_of_week=d.weekday(),
            is_holiday=_is_us_holiday(d),
            day_of_year=d.timetuple().tm_yday,
            temp_lag1_f=lag1_f,
            temp_lag2_f=lag2_f,
            temp_lag7_f=lag7_f,
            rolling7_avg_f=rolling7_f,
            apparent_hi_f=apparent_hi_by_date.get(d),
            dewpoint_hi_f=dewpoint_hi_by_date.get(d),
            wind_speed_mph=wind_speed_by_date.get(d),
            load_lag1_mw=load_lag1,
            load_lag7_mw=load_lag7,
            rolling7_load_mw=rolling7_load,
        ))
    return obs


# ---------------------------------------------------------------------------
# Feature vector
# ---------------------------------------------------------------------------

def _build_features(
    avg_f:         float,
    hi_f:          float,
    lo_f:          float,
    d:             date,
    lag1_f:        Optional[float],
    lag2_f:        Optional[float],
    lag7_f:        Optional[float] = None,
    rolling7_f:    Optional[float] = None,
    apparent_hi_f: Optional[float] = None,   # daily max apparent temp (heat index) °F
    dewpoint_hi_f: Optional[float] = None,   # daily max dewpoint temperature (°F)
    wind_speed_mph: Optional[float] = None,  # daily max 10m wind speed (mph)
    load_lag1_mw:  Optional[float] = None,   # yesterday's actual load (MW)
    load_lag7_mw:  Optional[float] = None,   # 7-days-ago actual load (MW)
    rolling7_load_mw: Optional[float] = None, # 7-day rolling avg load (MW)
) -> Tuple[list, float, float]:
    hdd, cdd       = compute_hdd_cdd(avg_f)
    hdd_hi, cdd_hi = compute_hdd_cdd(hi_f)
    hdd_lo, cdd_lo = compute_hdd_cdd(lo_f)

    days_in_year = 366.0 if calendar.isleap(d.year) else 365.0
    doy_rad = 2 * math.pi * d.timetuple().tm_yday / days_in_year
    dow = [1.0 if d.weekday() == i else 0.0 for i in range(7)]

    lag1 = lag1_f if lag1_f is not None else avg_f
    lag2 = lag2_f if lag2_f is not None else avg_f
    lag7 = lag7_f if lag7_f is not None else avg_f
    roll7 = rolling7_f if rolling7_f is not None else avg_f
    hdd_lag1, cdd_lag1 = compute_hdd_cdd(lag1)
    hdd_lag7, cdd_lag7 = compute_hdd_cdd(lag7)

    # Humidity features: how much apparent temp deviates from dry-bulb hi
    app_hi    = apparent_hi_f if apparent_hi_f is not None else hi_f
    humid_amp = app_hi - hi_f        # signed: >0 = heat index amplification, <0 = wind chill
    humid_cdd = max(0.0, humid_amp)  # positive-only: summer AC load amplification

    # Dewpoint depression: dry-bulb high minus dewpoint high (larger = drier air)
    dew_depression = (hi_f - dewpoint_hi_f) if dewpoint_hi_f is not None else 0.0

    wind_mph = wind_speed_mph if wind_speed_mph is not None else 0.0

    features = [
        hdd, cdd, hdd * cdd,                      # avg-based HDD/CDD + interaction (3)
        hdd_hi, cdd_hi,                            # high-temp HDD/CDD (2)
        hdd_lo, cdd_lo,                            # low-temp HDD/CDD (2)
        math.sin(doy_rad), math.cos(doy_rad),      # seasonality (2)
        *dow,                                      # day of week one-hot (7)
        float(_is_us_holiday(d)),                  # holiday flag (1)
        lag1, lag2,                                # T-1, T-2 avg temp (2)
        hdd_lag1, cdd_lag1,                        # T-1 HDD/CDD (2)
        float(_is_holiday_week(d)),                # holiday week flag (1)
        float(_is_bridge_day(d)),                  # bridge day flag (1)
        lag7,                                      # T-7 avg temp (1)
        hdd_lag7, cdd_lag7,                        # T-7 HDD/CDD (2)
        roll7,                                     # 7-day rolling avg temp (1)
        humid_amp,                                 # heat index vs dry-bulb (1)
        humid_cdd,                                 # positive humidity amplification (1)
        dew_depression,                            # dewpoint depression (°F) (1)
        wind_mph,                                  # max wind speed (mph) (1)
        # Load autocorrelation features (0.0 = missing sentinel; XGBoost handles gracefully)
        load_lag1_mw      if load_lag1_mw      is not None else 0.0,  # yesterday load (MW)
        load_lag7_mw      if load_lag7_mw      is not None else 0.0,  # 7-days-ago load (MW)
        rolling7_load_mw  if rolling7_load_mw  is not None else 0.0,  # 7-day rolling load (MW)
    ]
    return features, hdd, cdd  # 34 features total


def _forecast_inputs(avg_f, hi_f, lo_f, apparent_hi_f, dewpoint_hi_f, wind_mph) -> dict:
    """The weather a forecast day was built from, rounded for the record kept
    with each LoadForecast (temperature_modeling.agent). Not a model input."""
    def r(v):
        return round(float(v), 1) if v is not None else None
    return {"avg_f": r(avg_f), "hi_f": r(hi_f), "lo_f": r(lo_f),
            "apparent_hi_f": r(apparent_hi_f), "dewpoint_hi_f": r(dewpoint_hi_f),
            "wind_mph": r(wind_mph)}


def _obs_to_features(o: LoadObservation) -> list:
    feats, _, _ = _build_features(
        avg_f=o.avg_temp_f,
        hi_f=o.hi_temp_f,
        lo_f=o.lo_temp_f,
        d=o.date,
        lag1_f=o.temp_lag1_f,
        lag2_f=o.temp_lag2_f,
        lag7_f=o.temp_lag7_f,
        rolling7_f=o.rolling7_avg_f,
        apparent_hi_f=o.apparent_hi_f,
        dewpoint_hi_f=o.dewpoint_hi_f,
        wind_speed_mph=o.wind_speed_mph,
        load_lag1_mw=o.load_lag1_mw,
        load_lag7_mw=o.load_lag7_mw,
        rolling7_load_mw=o.rolling7_load_mw,
    )
    return feats


# ---------------------------------------------------------------------------
# Load correction model
# ---------------------------------------------------------------------------

class LoadCorrectionModel:
    """XGBoost model: daily PJM RTO load (MW) from temperature features."""

    def __init__(self):
        self._model     = None
        self._model_p10 = None   # p10 quantile model (lower confidence band)
        self._model_p90 = None   # p90 quantile model (upper confidence band)
        self._conformal_width_mw: Optional[float] = None  # symmetric conformal bound
        self._cqr_delta: Optional[float] = None           # CQR calibration offset (MW)

    def fit(self, observations: List[LoadObservation]) -> "LoadCorrectionModel":
        try:
            from xgboost import XGBRegressor
        except ImportError:
            from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor

        X = [_obs_to_features(o) for o in observations]
        y = [o.actual_load_mw for o in observations]

        # Reserve last 20% as calibration set; quantile models trained on 80%
        # so calibration residuals are truly out-of-sample for the quantile models.
        n = len(observations)
        n_cal   = min(200, max(30, n // 5))
        n_train = n - n_cal
        X_train, y_train = X[:n_train], y[:n_train]
        X_cal,   y_cal   = X[n_train:],  y[n_train:]

        _base_params = dict(
            n_estimators=500, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        )
        # Main model: trained on ALL data for best point-forecast generalisation
        self._model = XGBRegressor(**_base_params)
        self._model.fit(X, y)

        # Quantile models: trained on 80% so calibration set is out-of-sample
        try:
            self._model_p10 = XGBRegressor(
                **_base_params, objective="reg:quantileerror", quantile_alpha=0.1,
            )
            self._model_p10.fit(X_train, y_train)
            self._model_p90 = XGBRegressor(
                **_base_params, objective="reg:quantileerror", quantile_alpha=0.9,
            )
            self._model_p90.fit(X_train, y_train)
            log.info("Quantile models (p10/p90) trained OK")
        except Exception:
            log.warning("Quantile model training failed — falling back to GEFS spread")
            self._model_p10 = None
            self._model_p90 = None

        # ── Conformal calibration (Romano et al. 2019 CQR + symmetric fallback) ──
        q_idx = min(int(math.ceil(0.90 * (n_cal + 1))) - 1, n_cal - 1)

        cal_mean = list(self._model.predict(X_cal))
        scores   = sorted(abs(a - p) for a, p in zip(y_cal, cal_mean))
        self._conformal_width_mw = float(scores[q_idx])

        if self._model_p10 is not None:
            cal_p10 = list(self._model_p10.predict(X_cal))
            cal_p90 = list(self._model_p90.predict(X_cal))
            # CQR score: > 0 means interval missed y; < 0 means y was inside
            cqr = sorted(max(p10 - y, y - p90) for y, p10, p90 in zip(y_cal, cal_p10, cal_p90))
            self._cqr_delta = float(cqr[q_idx])
            log.info("CQR calibration: δ=%.0f MW, symmetric width=%.0f MW",
                     self._cqr_delta, self._conformal_width_mw)
        else:
            self._cqr_delta = None

        return self

    def predict(self, feature_rows: List[list]) -> List[float]:
        if self._model is None:
            raise RuntimeError("Model not fitted.")
        return [float(p) for p in self._model.predict(feature_rows)]

    def explain_prediction(self, feature_vector: list) -> Optional[list]:
        """
        Return Tree SHAP contributions (MW) for a single prediction using
        XGBoost's built-in pred_contribs (no shap library needed).
        Returns list of len(features)+1 values: per-feature MW contributions
        followed by the bias/base value. Returns None if unavailable.
        """
        if self._model is None:
            return None
        try:
            import xgboost as xgb
            dm = xgb.DMatrix([feature_vector])
            contribs = self._model.get_booster().predict(dm, pred_contribs=True)
            return [float(v) for v in contribs[0]]
        except Exception:
            return None

    def predict_with_uncertainty(
        self,
        forecast_temps_c:      Dict[str, List[float]],  # avg °C per location
        forecast_hi_c:         Dict[str, List[float]],  # daily high °C per location
        forecast_lo_c:         Dict[str, List[float]],  # daily low °C per location
        gefs_spread_c:         Dict[str, List[float]],  # GEFS spread °C (optional)
        forecast_dates:        List[date],
        recent_avg_temps_f:    List[float] = None,      # recent actual avg temps °F (oldest→newest)
        locations=None,                                  # ISO location list; defaults to PJM
        weighted_avg_fn=None,                            # ISO weighted-avg fn; defaults to PJM's
        forecast_apparent_hi_c: Dict[str, List[float]] = None,  # apparent_temp_max °C per location
        forecast_dewpoint_c:    Dict[str, List[float]] = None,  # dew_point_2m_max °C per location
        forecast_wind_kph:      Dict[str, List[float]] = None,  # wind_speed_10m_max km/h per location
        recent_actual_loads_mw: List[float] = None,     # recent actual daily loads MW (oldest→newest)
    ) -> List[LoadForecast]:
        """
        Produce a LoadForecast for each date, propagating temperature
        uncertainty from GEFS spread into load uncertainty.
        """
        _locs   = locations    if locations    is not None else PJM_LOAD_LOCATIONS
        _wt_avg = weighted_avg_fn if weighted_avg_fn is not None else weighted_avg_temp_f

        today = date.today()
        # Build a running list of avg temp forecasts (index 0 = today) for lags
        forecast_avg_f: List[Optional[float]] = []
        for i, d in enumerate(forecast_dates):
            temps_c = {
                loc["label"]: (forecast_temps_c.get(loc["label"]) or [None]*20)[i]
                for loc in _locs
                if (forecast_temps_c.get(loc["label"]) or [None]*20)[i] is not None
            }
            if temps_c:
                forecast_avg_f.append(_wt_avg(temps_c))
            else:
                forecast_avg_f.append(None)

        def _lag(i, lag):
            # lag=1 → day i-1, lag=7 → day i-7, etc.
            j = i - lag
            if j >= 0:
                return forecast_avg_f[j]
            if recent_avg_temps_f is not None:
                idx = len(recent_avg_temps_f) + j  # j is negative
                if 0 <= idx < len(recent_avg_temps_f):
                    return recent_avg_temps_f[idx]
            return None

        def _rolling7(i):
            vals = [_lag(i, k) for k in range(7)]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else None

        # Load autocorrelation lag helpers: use forecast mean for future days,
        # recent actuals for pre-forecast days (mirrors temperature lag pattern)
        # Pre-sized so a day skipped for missing temperatures can't slide later
        # days into the wrong lag slot (append() indexed by arrival, not by day).
        forecast_mean_loads: List[Optional[float]] = [None] * len(forecast_dates)

        def _load_lag(i, lag):
            j = i - lag
            if j >= 0:
                return forecast_mean_loads[j]
            if recent_actual_loads_mw is not None:
                idx = len(recent_actual_loads_mw) + j
                if 0 <= idx < len(recent_actual_loads_mw):
                    return recent_actual_loads_mw[idx]
            return None

        def _rolling7_load(i):
            vals = [_load_lag(i, k) for k in range(1, 8)]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else None

        results = []
        for i, d in enumerate(forecast_dates):
            avg_f = forecast_avg_f[i]
            if avg_f is None:
                continue

            # Daily hi/lo
            hi_c_vals = {
                loc["label"]: (forecast_hi_c.get(loc["label"]) or [None]*20)[i]
                for loc in _locs
                if (forecast_hi_c.get(loc["label"]) or [None]*20)[i] is not None
            }
            lo_c_vals = {
                loc["label"]: (forecast_lo_c.get(loc["label"]) or [None]*20)[i]
                for loc in _locs
                if (forecast_lo_c.get(loc["label"]) or [None]*20)[i] is not None
            }
            hi_f = _wt_avg(hi_c_vals) if hi_c_vals else avg_f + 5
            lo_f = _wt_avg(lo_c_vals) if lo_c_vals else avg_f - 5

            # Apparent temperature (heat index) for this day
            app_hi_c_vals = {}
            if forecast_apparent_hi_c:
                app_hi_c_vals = {
                    loc["label"]: (forecast_apparent_hi_c.get(loc["label"]) or [None]*20)[i]
                    for loc in _locs
                    if (forecast_apparent_hi_c.get(loc["label"]) or [None]*20)[i] is not None
                }
            app_hi_f = _wt_avg(app_hi_c_vals) if app_hi_c_vals else None

            # Dewpoint (°C → °F via _wt_avg which applies _c_to_f)
            dew_c_vals = {}
            if forecast_dewpoint_c:
                dew_c_vals = {
                    loc["label"]: (forecast_dewpoint_c.get(loc["label"]) or [None]*20)[i]
                    for loc in _locs
                    if (forecast_dewpoint_c.get(loc["label"]) or [None]*20)[i] is not None
                }
            dew_hi_f = _wt_avg(dew_c_vals) if dew_c_vals else None

            # Wind speed (km/h → mph)
            wind_f: Optional[float] = None
            if forecast_wind_kph:
                wkph_vals = {
                    loc["label"]: (forecast_wind_kph.get(loc["label"]) or [None]*20)[i]
                    for loc in _locs
                    if (forecast_wind_kph.get(loc["label"]) or [None]*20)[i] is not None
                }
                if wkph_vals:
                    tw = sum(loc["weight"] for loc in _locs if loc["label"] in wkph_vals)
                    wind_f = (sum(loc["weight"] * wkph_vals[loc["label"]]
                                  for loc in _locs if loc["label"] in wkph_vals) / tw) * 0.621371

            lag1  = _lag(i, 1)
            lag2  = _lag(i, 2)
            lag7  = _lag(i, 7)
            roll7 = _rolling7(i)
            ll1   = _load_lag(i, 1)
            ll7   = _load_lag(i, 7)
            ll_r7 = _rolling7_load(i)

            feats, hdd, cdd = _build_features(avg_f, hi_f, lo_f, d, lag1, lag2, lag7, roll7,
                                               apparent_hi_f=app_hi_f,
                                               dewpoint_hi_f=dew_hi_f,
                                               wind_speed_mph=wind_f,
                                               load_lag1_mw=ll1,
                                               load_lag7_mw=ll7,
                                               rolling7_load_mw=ll_r7)
            mean_load = self.predict([feats])[0]
            forecast_mean_loads[i] = mean_load  # used as lag for subsequent days

            # Confidence bands: prefer CQR-calibrated quantile models; fall back to GEFS spread
            if self._model_p10 is not None and self._model_p90 is not None:
                p_low  = float(self._model_p10.predict([feats])[0])
                p_high = float(self._model_p90.predict([feats])[0])
                # Apply CQR calibration — guarantees ≥90% empirical coverage
                # Use getattr for backward-compat with PKLs trained before conformal was added
                cqr_delta = getattr(self, '_cqr_delta', None)
                if cqr_delta is not None:
                    delta = max(0.0, cqr_delta)
                    p_low  -= delta
                    p_high += delta
            else:
                total_w = total_ws = 0.0
                for loc in _locs:
                    spreads = gefs_spread_c.get(loc["label"])
                    if spreads and i < len(spreads) and spreads[i] is not None:
                        w = loc["weight"]
                        total_ws += w * spreads[i] * 9 / 5
                        total_w  += w
                spread_f = (total_ws / total_w) if total_w > 0 else 3.0
                z = UNCERTAINTY_Z
                low_feats,  _, _ = _build_features(avg_f - z * spread_f, hi_f - z * spread_f,
                                                    lo_f - z * spread_f, d, lag1, lag2, lag7, roll7,
                                                    apparent_hi_f=app_hi_f,
                                                    dewpoint_hi_f=dew_hi_f, wind_speed_mph=wind_f,
                                                    load_lag1_mw=ll1, load_lag7_mw=ll7,
                                                    rolling7_load_mw=ll_r7)
                high_feats, _, _ = _build_features(avg_f + z * spread_f, hi_f + z * spread_f,
                                                    lo_f + z * spread_f, d, lag1, lag2, lag7, roll7,
                                                    apparent_hi_f=app_hi_f,
                                                    dewpoint_hi_f=dew_hi_f, wind_speed_mph=wind_f,
                                                    load_lag1_mw=ll1, load_lag7_mw=ll7,
                                                    rolling7_load_mw=ll_r7)
                p_low  = self.predict([low_feats])[0]
                p_high = self.predict([high_feats])[0]
                # Apply symmetric conformal width if available (getattr for backward compat)
                conf_w = getattr(self, '_conformal_width_mw', None)
                if conf_w is not None:
                    p_low  = mean_load - conf_w
                    p_high = mean_load + conf_w

            results.append(LoadForecast(
                valid_date=d,
                lead_days=(d - today).days,
                mean_load_mw=mean_load,
                low_load_mw=min(p_low, p_high),
                high_load_mw=max(p_low, p_high),
                hdd=hdd, cdd=cdd,
                avg_temp_f=avg_f,
                features=list(feats),
                inputs=_forecast_inputs(avg_f, hi_f, lo_f, app_hi_f, dew_hi_f, wind_f),
            ))

        return results


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def run_load_backtest(
    model: "LoadCorrectionModel",
    training_data_path: str,
    train_frac: float = 0.8,
) -> dict:
    """
    Load saved training observations, run model on all of them, compute errors.

    Returns
    -------
    {
        "dates":        ["2024-03-26", ...],
        "actual_gw":    [88.4, ...],
        "predicted_gw": [87.1, ...],
        "is_test":      [False, ..., True],  # last (1-train_frac) fraction
        "split_date":   "2025-09-10",
        "mape_train":   3.2,
        "mape_test":    3.7,
        "monthly_mape": {"2024-03": 3.1, ...},
    }
    """
    import json
    from collections import defaultdict
    from pathlib import Path

    path = Path(training_data_path)
    if not path.exists():
        return {}

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not raw:
        return {}

    obs: List[LoadObservation] = []
    for r in raw:
        try:
            obs.append(LoadObservation(
                date=date.fromisoformat(r["date"]),
                hdd=r["hdd"],
                cdd=r["cdd"],
                avg_temp_f=r["avg_temp_f"],
                hi_temp_f=r["hi_temp_f"],
                lo_temp_f=r["lo_temp_f"],
                actual_load_mw=r["actual_load_mw"],
                is_weekend=r["is_weekend"],
                day_of_week=r["day_of_week"],
                is_holiday=r["is_holiday"],
                day_of_year=r["day_of_year"],
                temp_lag1_f=r.get("temp_lag1_f"),
                temp_lag2_f=r.get("temp_lag2_f"),
                temp_lag7_f=r.get("temp_lag7_f"),
                rolling7_avg_f=r.get("rolling7_avg_f"),
                apparent_hi_f=r.get("apparent_hi_f"),
                dewpoint_hi_f=r.get("dewpoint_hi_f"),
                wind_speed_mph=r.get("wind_speed_mph"),
                load_lag1_mw=r.get("load_lag1_mw"),
                load_lag7_mw=r.get("load_lag7_mw"),
                rolling7_load_mw=r.get("rolling7_load_mw"),
            ))
        except (KeyError, ValueError):
            continue

    if not obs:
        return {}

    obs.sort(key=lambda o: o.date)

    # Compute load autocorrelation lags from actual_load_mw if not stored in JSON
    if obs and obs[0].load_lag1_mw is None:
        load_by_date = {o.date: o.actual_load_mw for o in obs}
        for o in obs:
            o.load_lag1_mw = load_by_date.get(o.date - timedelta(days=1))
            o.load_lag7_mw = load_by_date.get(o.date - timedelta(days=7))
            vals = [load_by_date.get(o.date - timedelta(days=k)) for k in range(1, 8)]
            vals = [v for v in vals if v is not None]
            o.rolling7_load_mw = sum(vals) / len(vals) if vals else None

    features      = [_obs_to_features(o) for o in obs]
    predicted_mw  = model.predict(features)

    n_test    = max(1, int(len(obs) * (1 - train_frac)))
    split_idx = len(obs) - n_test

    dates      = [o.date.isoformat() for o in obs]
    actual_mw  = [o.actual_load_mw   for o in obs]
    is_test    = [i >= split_idx for i in range(len(obs))]

    def _mape(actuals, preds):
        errs = [abs(a - p) / a * 100 for a, p in zip(actuals, preds) if a > 0]
        return round(sum(errs) / len(errs), 1) if errs else 0.0

    mape_train = _mape(actual_mw[:split_idx], predicted_mw[:split_idx])
    mape_test  = _mape(actual_mw[split_idx:], predicted_mw[split_idx:])

    mo_actual: dict = defaultdict(list)
    mo_pred:   dict = defaultdict(list)
    for o, pred in zip(obs, predicted_mw):
        key = o.date.strftime("%Y-%m")
        mo_actual[key].append(o.actual_load_mw)
        mo_pred[key].append(pred)

    monthly_mape = {
        k: round(
            sum(abs(a - p) / a * 100 for a, p in zip(mo_actual[k], mo_pred[k]))
            / len(mo_actual[k]),
            1,
        )
        for k in sorted(mo_actual)
    }

    return {
        "dates":        dates,
        "actual_gw":    [round(mw / 1000, 2) for mw in actual_mw],
        "predicted_gw": [round(mw / 1000, 2) for mw in predicted_mw],
        "is_test":      is_test,
        "split_date":   dates[split_idx] if split_idx < len(dates) else None,
        "mape_train":   mape_train,
        "mape_test":    mape_test,
        "monthly_mape": monthly_mape,
    }


# ---------------------------------------------------------------------------
# EIA official comparison data (actual demand + day-ahead forecast)
# ---------------------------------------------------------------------------

_PJM_COMPARISON_CACHE = os.path.join(
    os.path.dirname(__file__), "..", "..", "api_cache", "pjm_comparison_cache.json"
)


def fetch_pjm_official_comparison(
    session: requests.Session,
    lookback_days: int = 14,
) -> Dict[str, Dict]:
    """
    Fetch two EIA series for PJM and return daily GW values:
      - "actual"   : type=D  (actual hourly demand, past lookback_days days)
      - "da_fcst"  : type=DF (day-ahead demand forecast, today + ~1 day ahead)

    Returns:
        {
            "actual":  {date_str: gw},   # e.g. {"2026-03-20": 88.4, ...}
            "da_fcst": {date_str: gw},
        }
    """
    import json as _json, time as _time
    today = date.today()

    # Use disk cache — refresh once per day, fall back on rate-limit (429)
    _cache_path = _PJM_COMPARISON_CACHE
    if os.path.exists(_cache_path):
        try:
            cached = _json.loads(open(_cache_path).read())
            age_h = (_time.time() - os.path.getmtime(_cache_path)) / 3600
            if age_h < 6 and cached.get("actual") and today.isoformat() in str(cached):
                return cached
        except Exception:
            pass

    hist_start = today - timedelta(days=lookback_days)
    fwd_end    = today + timedelta(days=2)

    def _fetch_type(type_code: str, start: date, end: date) -> Dict[date, float]:
        all_rows: list = []
        offset = 0
        while True:
            params = {
                "api_key":              _EIA_KEY,
                "frequency":            "hourly",
                "data[0]":              "value",
                "facets[respondent][]": "PJM",
                "facets[type][]":       type_code,
                "start":                start.strftime("%Y-%m-%dT00"),
                "end":                  end.strftime("%Y-%m-%dT23"),
                "length":               5000,
                "offset":               offset,
                "sort[0][column]":      "period",
                "sort[0][direction]":   "asc",
            }
            # Don't use long-lived cache for these (data updates daily)
            try:
                r = session.get(_EIA_URL, params=params, timeout=30)
                r.raise_for_status()
                data = r.json()
            except Exception:
                break
            rows  = data.get("response", {}).get("data", [])
            total = int(data.get("response", {}).get("total", 0))
            all_rows.extend(rows)
            offset += 5000
            if offset >= total:
                break

        daily: Dict[date, list] = {}
        for row in all_rows:
            period = row.get("period", "")
            val    = row.get("value")
            if val is None:
                continue
            try:
                d = date.fromisoformat(period[:10])
                daily.setdefault(d, []).append(float(val))
            except (ValueError, TypeError):
                continue
        return {d: sum(v) / len(v) for d, v in daily.items() if v}

    actual  = _fetch_type("D",  hist_start, today)
    da_fcst = _fetch_type("DF", today,      fwd_end)

    result = {
        "actual":  {d.isoformat(): round(mw / 1000, 2) for d, mw in actual.items()},
        "da_fcst": {d.isoformat(): round(mw / 1000, 2) for d, mw in da_fcst.items()},
    }

    # Cache to disk so we don't hit EIA on every forecast refresh
    if result["actual"]:
        try:
            os.makedirs(os.path.dirname(_cache_path), exist_ok=True)
            open(_cache_path, "w").write(_json.dumps(result))
        except Exception:
            pass

    # Fall back to previous cache if EIA returned nothing (rate limit)
    if not result["actual"] and os.path.exists(_cache_path):
        try:
            return _json.loads(open(_cache_path).read())
        except Exception:
            pass

    return result


# ---------------------------------------------------------------------------
# PJM DataMiner 2 — official 7-day load forecast
# ---------------------------------------------------------------------------

def fetch_pjm_dataminer_7day(
    session: requests.Session,
) -> Dict[str, float]:
    """
    Fetch PJM's official 7-day-ahead load forecast from the DataMiner 2 API.
    Returns {date_str: avg_gw} for the next 7 days.
    Requires PJM_API_KEY environment variable (free registration at api.pjm.com).
    Falls back to cached data if the key is missing or the request fails.
    """
    import json as _json, time as _time

    cache_path = _PJM_7DAY_CACHE

    # Try disk cache first (refresh every 2 hours)
    if os.path.exists(cache_path):
        try:
            age_h = (_time.time() - os.path.getmtime(cache_path)) / 3600
            if age_h < 2:
                cached = _json.loads(open(cache_path).read())
                if cached:
                    return cached
        except Exception:
            pass

    if not _PJM_DATAMINER_KEY:
        # No key configured — return cached data if available
        if os.path.exists(cache_path):
            try:
                return _json.loads(open(cache_path).read())
            except Exception:
                pass
        return {}

    try:
        resp = session.get(
            f"{_PJM_DATAMINER_URL}/load_frcstd_7_day",
            headers={"Ocp-Apim-Subscription-Key": _PJM_DATAMINER_KEY, "Accept": "application/json"},
            params={
                "startRow":      1,
                "rowCount":      5000,
                "forecast_area": "RTO_COMBINED",
                "fields":        "forecast_datetime_beginning_ept,forecast_area,forecast_load_mw",
            },
            timeout=20,
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
    except Exception:
        if os.path.exists(cache_path):
            try:
                return _json.loads(open(cache_path).read())
            except Exception:
                pass
        return {}

    from collections import defaultdict
    daily: dict = defaultdict(list)
    for row in items:
        day = row.get("forecast_datetime_beginning_ept", "")[:10]
        mw  = row.get("forecast_load_mw")
        if day and mw is not None:
            daily[day].append(float(mw))

    result = {
        day: round(sum(vals) / len(vals) / 1000, 2)
        for day, vals in daily.items()
        if vals
    }

    if result:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            open(cache_path, "w").write(_json.dumps(result))
        except Exception:
            pass

    return result


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_load_model(model: LoadCorrectionModel, path: str = _MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Saved load model: {path}")


def load_load_model(path: str = _MODEL_PATH) -> LoadCorrectionModel:
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_load_model(
    model: LoadCorrectionModel,
    observations: List[LoadObservation],
    test_fraction: float = 0.2,
) -> dict:
    n_test = max(1, int(len(observations) * test_fraction))
    train  = observations[:-n_test]
    test   = observations[-n_test:]

    X_test = [_obs_to_features(o) for o in test]
    y_test = [o.actual_load_mw for o in test]
    y_pred = model.predict(X_test)

    rmse = math.sqrt(sum((p - a) ** 2 for p, a in zip(y_pred, y_test)) / len(y_test))
    mae  = sum(abs(p - a) for p, a in zip(y_pred, y_test)) / len(y_test)
    mape = sum(abs(p - a) / a for p, a in zip(y_pred, y_test) if a) / len(y_test) * 100

    return {
        "n_train":       len(train),
        "n_test":        len(test),
        "test_rmse_mw":  round(rmse, 1),
        "test_mae_mw":   round(mae, 1),
        "test_mape_pct": round(mape, 2),
    }
