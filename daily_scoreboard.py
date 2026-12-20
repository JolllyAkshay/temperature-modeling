"""
Daily forecast scoreboard: yesterday's day-ahead errors, ours next to each ISO's.

Every day this does two things:

  1. score   - for yesterday (UTC), takes the day-ahead forecast archived the
               day before and compares it with EIA-930 actual demand. Each
               ISO's own day-ahead forecast (EIA-930 type DF) is scored on the
               same day, so the two sit side by side.
  2. snapshot - reads today's forecast caches (written by the 6-hourly refresh)
               and archives each ISO's forecast for tomorrow and beyond, so it
               can be scored once the day is over.

The caches are overwritten every refresh and carry no issue time, which is
why the forecasts have to be archived here before they can be scored. Days
are UTC days, which is how the load models are trained.

Files (under --dir, default scoreboard/):
  forecast_archive.jsonl  one line per (issue_date, iso): the forecast as issued
  scoreboard.csv          one row per (date, iso): ours, official, actual, errors
  latest.md               yesterday's table plus rolling 30-day MAPE

Usage
    python daily_scoreboard.py score            # yesterday (UTC)
    python daily_scoreboard.py score --date 2026-12-16
    python daily_scoreboard.py snapshot --caches api_cache
"""

import argparse
import csv
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests



def _load_iso_actuals():
    # iso_actuals.py uses only the standard library; load the file directly so
    # the scoreboard doesn't import the whole package and its dependencies.
    import importlib.util
    p = Path(__file__).resolve().parent / "src" / "temperature_modeling" / "iso_actuals.py"
    spec = importlib.util.spec_from_file_location("iso_actuals", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


load_operator_actuals = _load_iso_actuals().load_operator_actuals

from benchmark_official_forecast import (
    EIA_RESPONDENT,
    daily_pairs,
    fetch_eia_hourly,
    hourly_by_type,
)

_HERE = Path(__file__).parent
ISOS = ["pjm", "caiso", "ercot", "miso", "nyiso", "isone", "spp"]
# ISOs whose day-ahead forecast in EIA-930 does not cover the same load as the
# EIA demand it is scored against, so their "ISO's own" numbers are not a fair
# comparison. Found with benchmark_official_forecast.py --breakdown over the
# year to 2026-12-14: CAISO's forecast sits 20-26% under demand in daylight
# hours (16-22 UTC) and 0-4% under overnight, a solar-shaped gap; SPP's sits a
# steady 8-10% over demand in every hour and month. Neither looks like a miss.
NOT_LIKE_FOR_LIKE = {
    "caiso": "forecast runs 20-26% under demand in daylight hours only",
    "spp": "forecast runs a steady 8-10% over demand in every hour",
}

CSV_FIELDS = ["date", "iso", "issue_date", "ours_mw", "official_mw", "actual_mw",
              "ours_err_pct", "official_err_pct"]


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def read_archive(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def snapshot_records(caches, issue_date):
    """{iso: cache payload} -> archive records for forecasts after issue_date."""
    recs = []
    for iso in ISOS:
        payload = caches.get(iso)
        if not payload:
            continue
        fc = []
        for d in payload.get("load") or []:
            if not d.get("date") or d.get("mean_load_gw") is None:
                continue
            if d["date"] <= issue_date:
                continue
            fc.append({
                "date": d["date"],
                "mean_mw": round(d["mean_load_gw"] * 1000),
                "low_mw": round(d["low_load_gw"] * 1000) if d.get("low_load_gw") is not None else None,
                "high_mw": round(d["high_load_gw"] * 1000) if d.get("high_load_gw") is not None else None,
            })
        if fc:
            recs.append({"issue_date": issue_date, "iso": iso, "forecasts": fc})
    return recs


def merge_archive(existing, new):
    """Append new records, keeping the first one for each (issue_date, iso)."""
    seen = {(r["issue_date"], r["iso"]) for r in existing}
    added = [r for r in new if (r["issue_date"], r["iso"]) not in seen]
    return existing + added, added


def day_ahead(archive, iso, target):
    """Our forecast for `target` issued the day before, or None."""
    issue = (date.fromisoformat(target) - timedelta(days=1)).isoformat()
    for r in archive:
        if r["iso"] == iso and r["issue_date"] == issue:
            for f in r["forecasts"]:
                if f["date"] == target:
                    return f["mean_mw"]
    return None


def _err(pred, actual):
    if pred is None or not actual:
        return None
    return round((pred - actual) / actual * 100, 2)


def score_rows(archive, target, daily_by_iso):
    """daily_by_iso: {iso: {date: (actual_mw, official_mw)}} -> scoreboard rows."""
    rows = []
    issue = (date.fromisoformat(target) - timedelta(days=1)).isoformat()
    for iso in ISOS:
        pair = (daily_by_iso.get(iso) or {}).get(target)
        actual, official = pair if pair else (None, None)
        ours = day_ahead(archive, iso, target)
        if actual is None and ours is None:
            continue
        rows.append({
            "date": target, "iso": iso, "issue_date": issue,
            "ours_mw": ours,
            "official_mw": round(official) if official is not None else None,
            "actual_mw": round(actual) if actual is not None else None,
            "ours_err_pct": _err(ours, actual),
            "official_err_pct": _err(official, actual),
        })
    return rows


def read_scoreboard(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in CSV_FIELDS[3:]:
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    return rows


def merge_scoreboard(existing, new):
    """Replace rows for the same (date, iso); keep the file sorted."""
    keys = {(r["date"], r["iso"]) for r in new}
    out = [r for r in existing if (r["date"], r["iso"]) not in keys] + new
    order = {iso: i for i, iso in enumerate(ISOS)}
    return sorted(out, key=lambda r: (r["date"], order.get(r["iso"], 99)))


def rolling_mape(rows, end, days=30):
    """{iso: (ours_mape, official_mape, n_days)} over the `days` days ending at end.

    Each ISO is scored only on days where both forecasts and the actual exist,
    so the two numbers compare like with like.
    """
    start = (date.fromisoformat(end) - timedelta(days=days - 1)).isoformat()
    out = {}
    for iso in ISOS:
        sub = [r for r in rows if r["iso"] == iso and start <= r["date"] <= end
               and r["ours_err_pct"] is not None and r["official_err_pct"] is not None]
        if not sub:
            continue
        out[iso] = (
            sum(abs(r["ours_err_pct"]) for r in sub) / len(sub),
            sum(abs(r["official_err_pct"]) for r in sub) / len(sub),
            len(sub),
        )
    return out


def _cell(x, fmt):
    return "n/a" if x is None else fmt % x


def render_markdown(day_rows, history, target):
    lines = ["# Day-ahead scoreboard for %s (UTC day)" % target, "",
             "| ISO | Ours (MW) | ISO's own (MW) | Actual (MW) | Our error | ISO's error |",
             "|---|---|---|---|---|---|"]
    for r in day_rows:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            r["iso"].upper() + ("*" if r["iso"] in NOT_LIKE_FOR_LIKE else ""),
            _cell(r["ours_mw"], "%.0f"),
            _cell(r["official_mw"], "%.0f"),
            _cell(r["actual_mw"], "%.0f"),
            _cell(r["ours_err_pct"], "%+.2f%%"),
            _cell(r["official_err_pct"], "%+.2f%%"),
        ))
    roll = rolling_mape(history, target)
    if roll:
        lines += ["", "## Last 30 days, mean absolute error",
                  "", "| ISO | Ours | ISO's own | Days |", "|---|---|---|---|"]
        for iso, (o, f, n) in roll.items():
            mark = "*" if iso in NOT_LIKE_FOR_LIKE else ""
            lines.append("| %s%s | %.2f%% | %.2f%% | %d |" % (iso.upper(), mark, o, f, n))
    flagged = [r["iso"] for r in day_rows if r["iso"] in NOT_LIKE_FOR_LIKE]
    if flagged:
        lines += ["", "\\* Not a fair comparison: the ISO's own forecast in EIA's data "
                  "covers different load than the demand it is scored against."]
        lines += ["- %s: %s." % (iso.upper(), NOT_LIKE_FOR_LIKE[iso]) for iso in flagged]
    missing = [r["iso"].upper() for r in day_rows if r["ours_mw"] is None]
    if missing:
        lines += ["", "No archived day-ahead forecast for: %s." % ", ".join(missing)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Network and file steps
# ---------------------------------------------------------------------------

def daily_actual_and_official(rows, target, min_hours=22):
    """EIA D and DF rows -> {target: (actual_mw, official_mw)} for one UTC day.

    Actual is the mean of every reported hour of the day, the same target our
    forecast is scored on. The ISO's forecast is scored on the hours where both
    series exist, so a missing forecast hour cannot pass for an error: official
    is the actual scaled by the forecast/actual ratio over those matched hours.
    Either is None when fewer than min_hours hours are reported.
    """
    hourly = hourly_by_type(rows)
    hrs = [v for p, v in hourly.get("D", {}).items() if p[:10] == target and v > 0]
    actual = sum(hrs) / len(hrs) if len(hrs) >= min_hours else None
    pairs = daily_pairs(hourly, min_hours)
    pair = pairs.get(date.fromisoformat(target))
    official = None
    if pair:
        fc_mean, ac_mean = pair
        official = actual * fc_mean / ac_mean if actual is not None else fc_mean
    if actual is None and official is None:
        return {}
    return {target: (actual, official)}


def fetch_daily(iso, target, session, api_key):
    """{target: (actual_mw, official_mw)} for one ISO."""
    d = date.fromisoformat(target)
    rows = fetch_eia_hourly(EIA_RESPONDENT[iso], d, d, session, api_key, refresh=True)
    return daily_actual_and_official(rows, target)


def write_scoreboard(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in CSV_FIELDS})


def cmd_score(args):
    target = args.date or (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    out_dir = Path(args.dir)
    archive = read_archive(out_dir / "forecast_archive.jsonl")
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})
    api_key = os.environ.get("EIA_API_KEY", "DEMO_KEY")
    daily = {}
    for iso in ISOS:
        try:
            daily[iso] = fetch_daily(iso, target, session, api_key)
        except SystemExit as exc:
            print("%s: EIA fetch failed (%s)" % (iso.upper(), str(exc)[:120]))
        if (daily.get(iso) or {}).get(target) is None:
            # EIA has refused GitHub runners since 2026-12-18: score against
            # the operator's own published load (no ISO forecast to compare).
            gw = load_operator_actuals(iso, args.operator_actuals).get(target)
            if gw is not None:
                daily[iso] = {target: (gw * 1000, None)}
                print("%s: actual load from the operator's own data" % iso.upper())
    rows = score_rows(archive, target, daily)
    history = merge_scoreboard(read_scoreboard(out_dir / "scoreboard.csv"), rows)
    write_scoreboard(out_dir / "scoreboard.csv", history)
    md = render_markdown(rows, history, target)
    (out_dir / "latest.md").write_text(md, encoding="utf-8")
    print(md)
    return rows


def cmd_snapshot(args):
    issue = args.issue_date or datetime.now(timezone.utc).date().isoformat()
    caches = {}
    for iso in ISOS:
        p = Path(args.caches) / ("%s_forecast_cache.json" % iso)
        if p.exists():
            caches[iso] = json.loads(p.read_text(encoding="utf-8"))
        else:
            print("%s: no cache at %s" % (iso.upper(), p))
    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "forecast_archive.jsonl"
    merged, added = merge_archive(read_archive(path), snapshot_records(caches, issue))
    with path.open("a", encoding="utf-8") as fh:
        for r in added:
            fh.write(json.dumps(r) + "\n")
    print("Archived %d forecasts issued %s (%s)"
          % (len(added), issue, ", ".join(r["iso"].upper() for r in added) or "none new"))
    return added


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--date")
    s.add_argument("--dir", default=str(_HERE / "scoreboard"))
    s.add_argument("--operator-actuals", default=str(_HERE / "api_cache" / "operator_actuals.json"),
                   help="operator load saved by fetch_operator_actuals.py, used where EIA has none")
    s.set_defaults(fn=cmd_score)
    n = sub.add_parser("snapshot")
    n.add_argument("--caches", default=str(_HERE / "api_cache"))
    n.add_argument("--issue-date")
    n.add_argument("--dir", default=str(_HERE / "scoreboard"))
    n.set_defaults(fn=cmd_snapshot)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
