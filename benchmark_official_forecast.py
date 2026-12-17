"""
Benchmark the load models against each ISO's own day-ahead forecast.

backtest_forecast_skill.py reports our operational error by lead. A number like
"1.2% at day 1" only means something next to what the grid operator itself
achieved on the same days. Every ISO files its day-ahead demand forecast with
EIA (Form EIA-930, type=DF) next to realized demand (type=D), so one source
covers all seven ISOs with the same definitions.

For each ISO this script:
  1. pulls hourly D and DF from the EIA v2 API over the test window,
  2. keeps only hours where both exist and averages them to UTC-day means
     (the same day definition the training data uses),
  3. scores the official day-ahead forecast with the same metrics as
     backtest_forecast_skill.py, and
  4. if a skill JSON from backtest_forecast_skill.py --json-out is given,
     prints the official number beside our day-1 and day-7 rows and scores
     the official forecast on exactly that ISO's held-out window.

Lead: EIA's DF is the BA's day-ahead forecast, so it is compared with our
lead-1 row. ISOs' own 2-to-7-day forecasts are not in EIA-930 and need each
ISO's archive (PJM Data Miner, ERCOT, NYISO files); that is a follow-up.

Usage:
    export EIA_API_KEY=...            # free key from eia.gov; DEMO_KEY is rate-limited
    python backtest_forecast_skill.py --iso all --max-lead 15 --seed-loads --json-out skill.json
    python benchmark_official_forecast.py --skill-json skill.json --json-out benchmark.json
    python benchmark_official_forecast.py --iso pjm --start 2026-01-01 --end 2026-06-30
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

_HERE = Path(__file__).parent
_EIA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
_CACHE_DIR = _HERE / "api_cache" / "official_benchmark"

# Repo ISO name -> EIA-930 respondent code.
EIA_RESPONDENT = {
    "pjm": "PJM",
    "caiso": "CISO",
    "ercot": "ERCO",
    "miso": "MISO",
    "nyiso": "NYIS",
    "isone": "ISNE",
    "spp": "SWPP",
}
ALL_ISOS = list(EIA_RESPONDENT)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def hourly_by_type(rows):
    """EIA rows -> {"D": {hour: mw}, "DF": {hour: mw}} keyed by the UTC period string."""
    out = {}
    for row in rows:
        t = row.get("type")
        period = row.get("period")
        val = row.get("value")
        if t is None or not period or val is None:
            continue
        try:
            out.setdefault(t, {})[period] = float(val)
        except (TypeError, ValueError):
            continue
    return out


def daily_pairs(hourly, min_hours=22):
    """Match forecast and actual hour by hour, then average each UTC day.

    Returns {date: (forecast_mean_mw, actual_mean_mw)} for days with at least
    min_hours matched hours. Unmatched hours are dropped on both sides so a gap
    in either series cannot bias the daily mean.
    """
    fc = hourly.get("DF", {})
    ac = hourly.get("D", {})
    buckets = {}
    for period, a in ac.items():
        f = fc.get(period)
        if f is None or a <= 0:
            continue
        d = date.fromisoformat(period[:10])
        buckets.setdefault(d, []).append((f, a))
    return {
        d: (statistics.mean(p[0] for p in v), statistics.mean(p[1] for p in v))
        for d, v in buckets.items() if len(v) >= min_hours
    }


def bias_breakdown(hourly):
    """Where the official forecast's error sits, from matched hours.

    A forecast that covers a different footprint than the demand it is scored
    against shows as a steady ratio across months and hours; a real forecast
    miss swings with season and time of day. Returns coverage (share of demand
    hours that have a forecast), the median and spread of forecast/actual, and
    the mean error in percent by calendar month and by UTC hour.
    """
    fc = hourly.get("DF", {})
    ac = {p: a for p, a in hourly.get("D", {}).items() if a > 0}
    pairs = [(p, fc[p], a) for p, a in ac.items() if p in fc]
    if not pairs:
        return None
    ratios = sorted(f / a for _, f, a in pairs)

    def q(x):
        return ratios[min(len(ratios) - 1, int(x * len(ratios)))]

    by_month, by_hour = {}, {}
    for p, f, a in pairs:
        err = (f - a) / a * 100
        by_month.setdefault(p[:7], []).append(err)
        by_hour.setdefault(int(p[11:13]), []).append(err)
    return {
        "coverage": len(pairs) / len(ac),
        "ratio_p10": q(0.10), "ratio_median": q(0.50), "ratio_p90": q(0.90),
        "bias_pct_by_month": {k: statistics.mean(v) for k, v in sorted(by_month.items())},
        "bias_pct_by_utc_hour": {k: statistics.mean(v) for k, v in sorted(by_hour.items())},
    }


def metrics(pairs):
    """Same definitions as backtest_forecast_skill._metrics, on (pred, actual) pairs."""
    pairs = list(pairs)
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


def score_window(daily, start, end):
    return metrics(v for d, v in daily.items() if start <= d <= end)


def skill_windows(skill_payload):
    """backtest_forecast_skill JSON -> {iso: (start, end, entry)}."""
    out = {}
    for entry in skill_payload:
        s, e = entry["window"]
        out[entry["iso"]] = (date.fromisoformat(s), date.fromisoformat(e), entry)
    return out


def comparison_rows(skill_payload, official):
    """Merge our skill table with the official scores, one row per ISO."""
    rows = []
    for iso, (start, end, entry) in skill_windows(skill_payload).items():
        by_lead = entry.get("by_lead", {})
        ours1 = by_lead.get("1") or {}
        ours7 = by_lead.get("7") or {}
        off = official.get(iso) or {}
        rows.append({
            "iso": iso,
            "window": [str(start), str(end)],
            "official_day_ahead_mape": off.get("mape"),
            "official_n": off.get("n"),
            "ours_day1_mape": ours1.get("mape"),
            "ours_day7_mape": ours7.get("mape"),
            "ours_perfect_weather_mape": (entry.get("perfect_foresight") or {}).get("mape"),
        })
    return rows


# ---------------------------------------------------------------------------
# EIA fetch (network)
# ---------------------------------------------------------------------------

def _get_with_retries(session, url, params, label, attempts=6):
    """GET that rides out EIA's slow responses, dropped connections and 5xx."""
    last = None
    for attempt in range(attempts):
        try:
            r = session.get(url, params=params, timeout=(15, 120))
        except requests.RequestException as exc:
            last = type(exc).__name__
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            last = "HTTP %d" % r.status_code
            time.sleep(10 * (attempt + 1))
            continue
        raise SystemExit("EIA HTTP %d for %s: %s" % (r.status_code, label, r.text[:200]))
    raise SystemExit("EIA: gave up on %s after %d tries (last: %s)" % (label, attempts, last))


def fetch_eia_hourly(respondent, start, end, session, api_key, refresh=False):
    """All hourly D and DF rows for one respondent, paged, cached to disk."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _CACHE_DIR / ("%s_%s_%s.json" % (respondent, start, end))
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))

    rows, offset = [], 0
    while True:
        params = {
            "api_key": api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": respondent,
            "facets[type][]": ["D", "DF"],
            "start": start.strftime("%Y-%m-%dT00"),
            "end": end.strftime("%Y-%m-%dT23"),
            "length": 5000,
            "offset": offset,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
        }
        r = _get_with_retries(session, _EIA_URL, params, respondent)
        resp = r.json().get("response", {})
        batch = resp.get("data", [])
        rows.extend(batch)
        offset += len(batch)
        if not batch or offset >= int(resp.get("total", 0)):
            break

    cache.write_text(json.dumps(rows), encoding="utf-8")
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _fmt(x, nd=2):
    return "-" if x is None else ("%.*f" % (nd, x))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--skill-json", help="output of backtest_forecast_skill.py --json-out")
    ap.add_argument("--iso", action="append", help="iso to score (repeatable) or 'all'")
    ap.add_argument("--start", help="YYYY-MM-DD, used when no --skill-json")
    ap.add_argument("--end", help="YYYY-MM-DD, used when no --skill-json")
    ap.add_argument("--min-hours", type=int, default=22)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--json-out")
    ap.add_argument("--breakdown", action="store_true",
                    help="also print where the official error sits, by month and hour")
    args = ap.parse_args(argv)

    skill = json.loads(Path(args.skill_json).read_text()) if args.skill_json else None
    if skill:
        windows = {iso: (s, e) for iso, (s, e, _) in skill_windows(skill).items()}
    else:
        if not (args.start and args.end):
            raise SystemExit("give --skill-json, or --start and --end")
        s, e = date.fromisoformat(args.start), date.fromisoformat(args.end)
        isos = ALL_ISOS if (not args.iso or "all" in args.iso) else args.iso
        windows = {iso: (s, e) for iso in isos}
    if args.iso and "all" not in args.iso:
        windows = {k: v for k, v in windows.items() if k in args.iso}

    unknown = [i for i in windows if i not in EIA_RESPONDENT]
    if unknown:
        raise SystemExit("no EIA respondent for %s" % ", ".join(unknown))

    api_key = os.environ.get("EIA_API_KEY", "DEMO_KEY")
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})

    official, breakdowns = {}, {}
    for iso, (s, e) in windows.items():
        rows = fetch_eia_hourly(EIA_RESPONDENT[iso], s, e, session, api_key, args.refresh)
        hourly = hourly_by_type(rows)
        daily = daily_pairs(hourly, args.min_hours)
        official[iso] = score_window(daily, s, e)
        m = official[iso] or {}
        print("%-6s %s..%s  official day-ahead MAPE %s%%  bias %s MW  (n=%s days)"
              % (iso.upper(), s, e, _fmt(m.get("mape")), _fmt(m.get("bias"), 0), m.get("n", 0)))
        if args.breakdown:
            b = bias_breakdown(hourly)
            if b:
                breakdowns[iso] = b
                print("       coverage %.1f%%  forecast/actual p10 %.3f  median %.3f  p90 %.3f"
                      % (b["coverage"] * 100, b["ratio_p10"], b["ratio_median"], b["ratio_p90"]))
                print("       bias %% by month: " + "  ".join(
                    "%s %+.1f" % (k, v) for k, v in b["bias_pct_by_month"].items()))
                print("       bias %% by UTC hour: " + "  ".join(
                    "%02d %+.1f" % (k, v) for k, v in b["bias_pct_by_utc_hour"].items()))

    out = {"official": official}
    if breakdowns:
        out["breakdown"] = breakdowns
    if skill:
        rows = comparison_rows(skill, official)
        out["comparison"] = rows
        print("\n  %-6s  %10s  %10s  %10s  %10s"
              % ("ISO", "ISO DA %", "Ours d1 %", "Ours d7 %", "Perfect %"))
        print("  " + "-" * 54)
        for r in rows:
            print("  %-6s  %10s  %10s  %10s  %10s" % (
                r["iso"].upper(), _fmt(r["official_day_ahead_mape"]),
                _fmt(r["ours_day1_mape"]), _fmt(r["ours_day7_mape"]),
                _fmt(r["ours_perfect_weather_mape"])))
        print("\n  ISO DA = the ISO's own day-ahead forecast filed with EIA (lead ~1 day),")
        print("  scored on the same held-out days as our model.")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print("\nWrote %s" % args.json_out)
    return out


if __name__ == "__main__":
    main()
