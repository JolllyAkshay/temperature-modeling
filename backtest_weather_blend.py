"""
Does blending weather models cut load-forecast error? An honest backtest.

For each grid it replays the load forecast over a held-out window, feeding the
same load model the temperatures each weather model actually forecast 1 to 7
days ahead (Open-Meteo's previous-runs archive, ``temperature_2m_previous_dayN``),
and scores the loads against realized load. Arms:

* ``best_match``   what the live forecast uses today (GFS/HRRR over the US)
* each other model on its own
* ``blend_equal``  plain average of best_match and every other model
* ``blend_weighted`` weights = 1 / mean squared temperature error, fitted on the
  first half of the window (all grids pooled) and scored on the second half

Weather is also scored directly: the grid's weighted daily mean temperature
against ERA5 reanalysis, by lead.

Honesty notes, printed with the results:
* leads 8 to 15 are not scored: the archive stops at day 7, and the daily
  ensemble archive only started on Dec 19, 2026;
* every arm uses the same load model and the same days, so the *difference*
  between arms is fair even though the live models were fit on data that
  overlaps the window (absolute error levels are optimistic);
* NYISO, ISO-NE and SPP models also read dew point, apparent temperature and
  wind; like the earlier backtests this feeds temperature only, in every arm.

Open-Meteo's free tier is rate limited (per minute, hour and day). Requests
are cached on disk, paced under a budget, and on a daily-limit refusal the
run stops and reports what it has; rerunning resumes from the cache.

Usage:
    python backtest_weather_blend.py --probe-only
    python backtest_weather_blend.py --iso pjm --iso caiso
    python backtest_weather_blend.py            # all 7 grids
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import deque
from datetime import date, timedelta
from pathlib import Path

import requests

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "src"))

PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

CACHE_DIR = _HERE / "api_cache" / "weather_blend"
OUT_DIR = _HERE / "results" / "weather_blend"
MAX_LEAD = 7
BASE = "best_match"
ALL_ISOS = ["pjm", "ercot", "miso", "caiso", "nyiso", "isone", "spp"]

# In priority order: the backtest keeps the first --max-models that the
# archive actually has for both lead 1 and lead 7.
CANDIDATES = [
    "ecmwf_ifs025",
    "ecmwf_aifs025_single",
    "ncep_aigfs025",
    "google_weathernext2",
    "icon_seamless",
    "gem_seamless",
    "ukmo_seamless",
    "jma_seamless",
]


class DailyLimit(Exception):
    pass


# ---------------------------------------------------------------------------
# Rate-limited, cached Open-Meteo access
# ---------------------------------------------------------------------------

class Client:
    """Paces calls by Open-Meteo's weighted count (a call counts once per
    10 variables and per 14 days) and caches every response on disk."""

    def __init__(self, per_minute=450, per_hour=4000, max_calls=None):
        self.max_calls = max_calls
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "temperature-modeling-backtest/1.0"
        self.per_minute, self.per_hour = per_minute, per_hour
        self.minute, self.hour = deque(), deque()
        self.used = 0.0

    @staticmethod
    def weight(n_vars, n_days):
        return max(1.0, n_vars / 10.0) * max(1.0, n_days / 14.0)

    def _pace(self, w):
        while True:
            now = time.time()
            while self.minute and now - self.minute[0][0] > 60:
                self.minute.popleft()
            while self.hour and now - self.hour[0][0] > 3600:
                self.hour.popleft()
            m = sum(x for _, x in self.minute)
            h = sum(x for _, x in self.hour)
            if m + w <= self.per_minute and h + w <= self.per_hour:
                self.minute.append((now, w))
                self.hour.append((now, w))
                self.used += w
                return
            wait = (60 - (now - self.minute[0][0]) + 1) if m + w > self.per_minute \
                else (3600 - (now - self.hour[0][0]) + 5)
            print("      pacing: waiting %.0f s (used %.0f weighted calls so far)"
                  % (wait, self.used), flush=True)
            time.sleep(max(wait, 1))

    def get(self, url, params, cache_key, n_vars, n_days):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache = CACHE_DIR / (cache_key + ".json")
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        w = self.weight(n_vars, n_days)
        if self.max_calls is not None and self.used + w > self.max_calls:
            raise DailyLimit("this run's budget of %d weighted calls is used up" % self.max_calls)
        for attempt in range(6):
            self._pace(w)
            try:
                r = self.s.get(url, params=params, timeout=180)
            except requests.RequestException as exc:
                print("      network error %s, retrying" % exc, flush=True)
                time.sleep(15 * (attempt + 1))
                continue
            if r.status_code == 200:
                data = r.json()
                cache.write_text(json.dumps(data), encoding="utf-8")
                return data
            text = r.text[:300]
            if r.status_code == 429:
                low = text.lower()
                if "daily" in low:
                    raise DailyLimit(text)
                wait = 3610 if "hour" in low else 65
                print("      HTTP 429 (%s), waiting %d s" % (text[:80], wait), flush=True)
                time.sleep(wait)
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(20 * (attempt + 1))
                continue
            # 400 = a model or variable Open-Meteo doesn't have: not retryable.
            return {"error": True, "status": r.status_code, "reason": text}
        return {"error": True, "status": "retries", "reason": "exhausted retries"}


# ---------------------------------------------------------------------------
# Probe which models exist where
# ---------------------------------------------------------------------------

def probe(client, models, lat, lon):
    """For each model: share of non-null lead-1 and lead-7 hours in two
    archive weeks, and how many days of each daily variable the live
    forecast API returns."""
    weeks = [(date(2025, 7, 7), date(2025, 7, 13)), (date(2026, 1, 5), date(2026, 1, 11))]
    out = {}
    for m in [BASE] + list(models):
        rec = {"archive": {}, "forecast": {}}
        for a, b in weeks:
            d = client.get(PREV_RUNS_URL, {
                "latitude": lat, "longitude": lon, "models": m,
                "hourly": "temperature_2m_previous_day1,temperature_2m_previous_day7",
                "start_date": a.isoformat(), "end_date": b.isoformat(), "timezone": "UTC",
            }, "probe_prev_%s_%s" % (m, a), 2, 7)
            if d.get("error"):
                rec["archive"][str(a)] = {"error": d.get("reason")}
                continue
            h = d.get("hourly", {})
            def share(v):
                vals = h.get(v) or []
                return round(sum(x is not None for x in vals) / len(vals), 3) if vals else 0.0
            rec["archive"][str(a)] = {"lead1": share("temperature_2m_previous_day1"),
                                      "lead7": share("temperature_2m_previous_day7")}
        d = client.get(FORECAST_URL, {
            "latitude": lat, "longitude": lon, "models": m,
            "daily": "temperature_2m_max,temperature_2m_min,apparent_temperature_max,"
                     "dew_point_2m_max,wind_speed_10m_max",
            "forecast_days": 16, "temperature_unit": "fahrenheit", "timezone": "auto",
        }, "probe_fc_%s_%s" % (m, date.today()), 5, 16)
        if d.get("error"):
            rec["forecast"] = {"error": d.get("reason")}
        else:
            daily = d.get("daily", {})
            for k, vals in daily.items():
                if k == "time":
                    continue
                vals = vals or []
                last = max((i + 1 for i, v in enumerate(vals) if v is not None), default=0)
                rec["forecast"][k.replace("_" + m, "")] = last
        out[m] = rec
    return out


def usable(rec):
    arch = rec.get("archive", {})
    return bool(arch) and all(isinstance(v, dict) and v.get("lead1", 0) > 0.8
                              and v.get("lead7", 0) > 0.8 for v in arch.values())


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).lower()


def iso_config(iso):
    import importlib
    from temperature_modeling.pjm_load import load_load_model
    if iso == "caiso":
        from temperature_modeling.caiso import CAISO_LOAD_LOCATIONS
        from temperature_modeling.caiso_load import load_caiso_model, weighted_avg_temp_f_caiso
        return dict(locations=CAISO_LOAD_LOCATIONS, wavg=weighted_avg_temp_f_caiso,
                    model=load_caiso_model(),
                    training=_HERE / "api_cache" / "caiso_load_training.json")
    if iso == "pjm":
        from temperature_modeling.pjm import PJM_LOAD_LOCATIONS
        from temperature_modeling.pjm_load import weighted_avg_temp_f
        return dict(locations=PJM_LOAD_LOCATIONS, wavg=weighted_avg_temp_f,
                    model=load_load_model(),
                    training=_HERE / "api_cache" / "pjm_load_training.json")
    geo = importlib.import_module("temperature_modeling.%s" % iso)
    mod = importlib.import_module("temperature_modeling.%s_load" % iso)
    return dict(locations=getattr(geo, "%s_LOAD_LOCATIONS" % iso.upper()),
                wavg=getattr(mod, "weighted_avg_temp_f_%s" % iso),
                model=load_load_model(getattr(mod, "_%s_MODEL_PATH" % iso.upper())),
                training=_HERE / "api_cache" / ("%s_load_training.json" % iso))


def daily_stats(hourly, var):
    """Hourly series -> {date: (mean, max, min)} degC, UTC days (4+ values)."""
    times, vals = hourly.get("time") or [], hourly.get(var)
    if vals is None:
        return {}
    b = {}
    for t, v in zip(times, vals):
        if v is not None:
            b.setdefault(date.fromisoformat(t[:10]), []).append(v)
    return {d: (statistics.mean(vs), max(vs), min(vs)) for d, vs in b.items() if len(vs) >= 4}


def fetch_model(client, iso, loc, model, start, end):
    """{lead: {date: (mean, max, min)}} for one model at one location."""
    hourly = ["temperature_2m_previous_day%d" % k for k in range(1, MAX_LEAD + 1)]
    d = client.get(PREV_RUNS_URL, {
        "latitude": loc["lat"], "longitude": loc["lon"], "models": model,
        "hourly": ",".join(hourly), "timezone": "UTC",
        "start_date": start.isoformat(), "end_date": end.isoformat(),
    }, "prev_%s_%s_%s_%s_%s" % (iso, _slug(loc["label"]), model, start, end),
        len(hourly), (end - start).days + 1)
    if d.get("error"):
        return None
    h = d.get("hourly", {})
    return {k: daily_stats(h, "temperature_2m_previous_day%d" % k) for k in range(1, MAX_LEAD + 1)}


def fetch_era5(client, iso, loc, start, end):
    d = client.get(ARCHIVE_URL, {
        "latitude": loc["lat"], "longitude": loc["lon"],
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
        "timezone": "UTC", "start_date": start.isoformat(), "end_date": end.isoformat(),
    }, "era5_%s_%s_%s_%s" % (iso, _slug(loc["label"]), start, end), 3, (end - start).days + 1)
    if d.get("error"):
        return {}
    dl = d.get("daily", {})
    out = {}
    for t, a, b, c in zip(dl.get("time", []), dl.get("temperature_2m_mean", []),
                          dl.get("temperature_2m_max", []), dl.get("temperature_2m_min", [])):
        if None not in (a, b, c):
            out[date.fromisoformat(t)] = (a, b, c)
    return out


# ---------------------------------------------------------------------------
# Blend and replay
# ---------------------------------------------------------------------------

def blend_stat(per_model, weights, lead, d):
    """Weighted mean of (mean, max, min) over the models that have this day."""
    acc, wsum = [0.0, 0.0, 0.0], 0.0
    for m, w in weights.items():
        st = (per_model.get(m) or {}).get(lead, {}).get(d)
        if st is None or w <= 0:
            continue
        for i in range(3):
            acc[i] += st[i] * w
        wsum += w
    return tuple(a / wsum for a in acc) if wsum > 0 else None


def c_to_f(c):
    return c * 9 / 5 + 32


def accepts_seed(model):
    import inspect
    return "recent_actual_loads_mw" in inspect.signature(model.predict_with_uncertainty).parameters


def metrics(pairs):
    if not pairs:
        return None
    errs = [p - a for p, a in pairs]
    return {"n": len(pairs),
            "mape": round(statistics.mean(abs(p - a) / a * 100 for p, a in pairs), 3),
            "mae": round(statistics.mean(abs(e) for e in errs), 1),
            "bias": round(statistics.mean(errs), 1)}


def prepare_iso(client, iso, models, max_days):
    cfg = iso_config(iso)
    rows = json.loads(cfg["training"].read_text(encoding="utf-8"))
    actual = {date.fromisoformat(r["date"]): r["actual_load_mw"] for r in rows
              if r.get("actual_load_mw")}
    dates = sorted(actual)
    n_test = max(1, int(len(dates) * 0.2))
    test = dates[-n_test:][-max_days:]
    t0, t1 = test[0], test[-1]
    start, end = t0 - timedelta(days=10), t1
    print("\n%s: window %s .. %s (%d days), %d locations, models %s"
          % (iso.upper(), t0, t1, len(test), len(cfg["locations"]), ", ".join([BASE] + models)),
          flush=True)
    wx, era5 = {}, {}
    for i, loc in enumerate(cfg["locations"], 1):
        era5[loc["label"]] = fetch_era5(client, iso, loc, start, end)
        wx[loc["label"]] = {}
        for m in [BASE] + models:
            got = fetch_model(client, iso, loc, m, start, end)
            if got is not None:
                wx[loc["label"]][m] = got
        print("    [%d/%d] %s: %s" % (i, len(cfg["locations"]), loc["label"],
                                      ",".join(wx[loc["label"]])), flush=True)
    return dict(cfg=cfg, actual=actual, test=test, wx=wx, era5=era5)


def iso_temp_f(locations, wavg, per_loc_stat):
    vals = {loc["label"]: per_loc_stat[loc["label"]] for loc in locations
            if per_loc_stat.get(loc["label"]) is not None}
    return wavg(vals) if len(vals) == len(locations) else None


def weather_errors(prep, arms):
    """{arm: {lead: [(date, forecast_f - era5_f)]}} for the ISO-weighted mean."""
    cfg, wx, era5 = prep["cfg"], prep["wx"], prep["era5"]
    locs, wavg = cfg["locations"], cfg["wavg"]
    out = {a: {k: [] for k in range(1, MAX_LEAD + 1)} for a in arms}
    for d in prep["test"]:
        truth = iso_temp_f(locs, wavg, {l["label"]: (era5[l["label"]].get(d) or (None,))[0]
                                        for l in locs})
        if truth is None:
            continue
        for a, w in arms.items():
            for k in range(1, MAX_LEAD + 1):
                st = {l["label"]: (blend_stat(wx[l["label"]], w, k, d) or (None,))[0]
                      for l in locs}
                f = iso_temp_f(locs, wavg, st)
                if f is not None:
                    out[a][k].append((d, f - truth))
    return out


def replay(prep, arms, days):
    """{arm: {lead: [(pred, actual)]}} over issue dates whose day-1 target is in days."""
    cfg, wx, era5, actual = prep["cfg"], prep["wx"], prep["era5"], prep["actual"]
    locs, wavg, model = cfg["locations"], cfg["wavg"], cfg["model"]
    seed = accepts_seed(model)
    out = {a: {k: [] for k in range(1, MAX_LEAD + 1)} for a in arms}
    for first in days:
        t = first - timedelta(days=1)
        horizon = [t + timedelta(days=i + 1) for i in range(MAX_LEAD)]
        recent = [iso_temp_f(locs, wavg, {l["label"]: (era5[l["label"]].get(t - timedelta(days=k))
                                                        or (None,))[0] for l in locs})
                  for k in range(6, -1, -1)]
        if any(v is None for v in recent):
            continue
        hist = None
        if seed:
            hist = [actual.get(t - timedelta(days=k)) for k in range(6, -1, -1)]
            if any(v is None for v in hist):
                continue
        for a, w in arms.items():
            temps, his, los = {}, {}, {}
            ok = True
            for l in locs:
                row = [blend_stat(wx[l["label"]], w, i + 1, d) for i, d in enumerate(horizon)]
                if any(r is None for r in row):
                    ok = False
                    break
                temps[l["label"]] = [r[0] for r in row]
                his[l["label"]] = [r[1] for r in row]
                los[l["label"]] = [r[2] for r in row]
            if not ok:
                continue
            kw = dict(forecast_temps_c=temps, forecast_hi_c=his, forecast_lo_c=los,
                      gefs_spread_c={}, forecast_dates=horizon, recent_avg_temps_f=recent,
                      locations=locs, weighted_avg_fn=wavg)
            if seed:
                kw["recent_actual_loads_mw"] = hist
            try:
                fcs = model.predict_with_uncertainty(**kw)
            except Exception as exc:
                print("    %s predict failed %s: %s" % (a, t, exc))
                continue
            for f in fcs:
                k = (f.valid_date - t).days
                if 1 <= k <= MAX_LEAD and f.valid_date in actual:
                    out[a][k].append((f.mean_load_mw, actual[f.valid_date]))
    return out


def fit_weights(weather_errs_first_half, models):
    """Global inverse-MSE weights over all grids and leads 1-7."""
    sq = {m: [] for m in models}
    for per_iso in weather_errs_first_half:
        for m in models:
            for k, errs in per_iso.get(m, {}).items():
                sq[m].extend(e * e for _, e in errs)
    inv = {m: 1.0 / statistics.mean(v) for m, v in sq.items() if v}
    tot = sum(inv.values())
    return {m: round(v / tot * len(inv), 3) for m, v in inv.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", action="append", default=None)
    ap.add_argument("--models", default=",".join(CANDIDATES),
                    help="candidate models, in priority order")
    ap.add_argument("--max-models", type=int, default=3,
                    help="extra models kept after the probe (quota)")
    ap.add_argument("--max-days", type=int, default=150,
                    help="score at most the last N days of each grid's test window")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--per-hour", type=int, default=3000)
    ap.add_argument("--max-calls", type=int, default=5500,
                    help="stop after this many weighted calls, leaving the rest of "
                         "the day's free allowance for the live refresh; rerun resumes")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = Client(per_hour=args.per_hour, max_calls=args.max_calls)

    from temperature_modeling.pjm import PJM_LOAD_LOCATIONS
    ref = PJM_LOAD_LOCATIONS[0]
    cands = [m.strip() for m in args.models.split(",") if m.strip()]
    pr = probe(client, cands, ref["lat"], ref["lon"])
    (out_dir / "probe.json").write_text(json.dumps(pr, indent=2), encoding="utf-8")
    print("Probe:")
    for m, rec in pr.items():
        print("  %-24s archive %s  forecast days %s" % (
            m, rec["archive"], {k: v for k, v in rec["forecast"].items()}))
    models = [m for m in cands if usable(pr.get(m, {}))][:args.max_models]
    print("Models with lead 1 and lead 7 in the archive (kept): %s" % ", ".join(models))
    if args.probe_only or not models:
        return

    isos = args.iso or ALL_ISOS
    preps, notes = {}, []
    try:
        for iso in isos:
            cfg_path = _HERE / "api_cache" / ("%s_load_training.json" % iso)
            if not cfg_path.exists():
                notes.append("%s: no training/actuals file, skipped" % iso)
                continue
            preps[iso] = prepare_iso(client, iso, models, args.max_days)
    except DailyLimit as exc:
        notes.append("Stopped during %s (Open-Meteo limit or run budget); rerun to resume (%s)"
                     % (iso, str(exc)[:120]))
        print(notes[-1], flush=True)

    single = {m: {m: 1.0} for m in [BASE] + models}
    equal = {m: 1.0 for m in [BASE] + models}

    # Weights from the first half of every window, all grids pooled.
    first_half_errs = []
    halves = {}
    for iso, p in preps.items():
        mid = len(p["test"]) // 2
        halves[iso] = (p["test"][:mid], p["test"][mid:])
        sub = dict(p, test=halves[iso][0])
        first_half_errs.append(weather_errors(sub, single))
    weights = fit_weights(first_half_errs, [BASE] + models) if first_half_errs else equal
    arms = dict(single)
    arms["blend_equal"] = equal
    arms["blend_weighted"] = weights

    summary = {"models": [BASE] + models, "weights_fitted_on_first_half": weights,
               "max_lead": MAX_LEAD, "notes": notes, "grids": {},
               "weighted_calls_used_this_run": round(client.used)}
    for iso, p in preps.items():
        first, second = halves[iso]
        werr = weather_errors(dict(p, test=second), arms)
        load2 = replay(p, arms, second)
        loadfull = replay(p, {BASE: single[BASE], "blend_equal": equal}, p["test"])
        g = {"window": [str(p["test"][0]), str(p["test"][-1])],
             "scored_half": [str(second[0]), str(second[-1])] if second else None,
             "weather_mae_f": {}, "load_second_half": {}, "load_full_window": {}}
        for a in arms:
            g["weather_mae_f"][a] = {
                str(k): (round(statistics.mean(abs(e) for _, e in v), 2) if v else None)
                for k, v in werr[a].items()}
            g["load_second_half"][a] = {str(k): metrics(v) for k, v in load2[a].items()}
        for a in loadfull:
            g["load_full_window"][a] = {str(k): metrics(v) for k, v in loadfull[a].items()}
        summary["grids"][iso] = g

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, out_dir / "report.txt")
    print((out_dir / "report.txt").read_text(encoding="utf-8"))


def write_report(s, path):
    L = []
    L.append("Weather-model blend backtest, leads 1-%d" % s["max_lead"])
    L.append("Models: %s" % ", ".join(s["models"]))
    L.append("Inverse-MSE weights (first half, all grids): %s" % s["weights_fitted_on_first_half"])
    for n in s["notes"]:
        L.append("NOTE: " + n)
    L.append("")
    L.append("Load MAPE %, full window: best_match -> blend_equal (change)")
    L.append("%-6s %s" % ("grid", "  ".join("d%-15d" % k for k in range(1, s["max_lead"] + 1))))
    for iso, g in s["grids"].items():
        b, e = g["load_full_window"].get(BASE, {}), g["load_full_window"].get("blend_equal", {})
        cells = []
        for k in range(1, s["max_lead"] + 1):
            mb, me = b.get(str(k)), e.get(str(k))
            cells.append("%.2f->%.2f(%+.2f)" % (mb["mape"], me["mape"], me["mape"] - mb["mape"])
                         if mb and me else "-")
        L.append("%-6s %s" % (iso, "  ".join("%-16s" % c for c in cells)))
    L.append("")
    L.append("Second half of each window (weights fitted on first half), load MAPE % by arm")
    for iso, g in s["grids"].items():
        L.append("  %s  (%s .. %s)" % (iso.upper(), *(g["scored_half"] or ["-", "-"])))
        for a, by in g["load_second_half"].items():
            row = ["%.2f" % by[str(k)]["mape"] if by.get(str(k)) else "  -  "
                   for k in range(1, s["max_lead"] + 1)]
            n = by.get("1", {}) or {}
            L.append("    %-22s %s  n=%s" % (a, " ".join("%6s" % r for r in row), n.get("n")))
    L.append("")
    L.append("Weather: grid-weighted daily mean temperature MAE vs ERA5 (F), second half")
    for iso, g in s["grids"].items():
        L.append("  %s" % iso.upper())
        for a, by in g["weather_mae_f"].items():
            L.append("    %-22s %s" % (a, " ".join("%6s" % (by[str(k)] if by.get(str(k)) is not None
                                                           else "-")
                                                for k in range(1, s["max_lead"] + 1))))
    L.append("")
    L.append("Same load model and same days in every arm, so differences are fair; absolute")
    L.append("levels are optimistic (live models were fit on data overlapping the window).")
    L.append("Leads 8-15 not scored: the previous-runs archive stops at day 7.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
