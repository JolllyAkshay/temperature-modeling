"""
Backtest: average the load over weather ensemble members vs. load from the
members' averaged weather.

For every day saved by archive_ensemble_members.py (GitHub releases tagged
ensemble-archive-YYYY-MM), and every grid, this runs the trained load model
on each member of each ensemble out to 15 days, exactly as
temperature_modeling/member_loads.py does in the live refresh, and scores
against actual daily load wherever the day is over:

    member_avg    average of the member loads (each ensemble, then all five
                  with equal weight: "pooled")
    mean_weather  one run on the members' averaged weather
    control       the control member alone (per ensemble only)

Both arms use the same three-hourly weather, the same seeds (the seven actual
days of load and eight days of observed temperature before the issue day) and
the live forecast's level correction, so their difference is only the
averaging. Lead 0 is the issue day itself.

What it can't show yet: the archive starts on 2026-12-19, so a day-14 score
needs a forecast issued 14 days before an actual that is in. The report says
how many scored days each lead has.

Usage
    python backtest_member_average.py                      # all archived days
    python backtest_member_average.py --isos pjm,miso --out results/member_average
Needs the models in api_cache/<iso>_load_model.pkl and EIA_API_KEY for actuals.
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "src"))

from temperature_modeling import level_correction  # noqa: E402
from temperature_modeling import member_loads as ml  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("member_average_backtest")

ISOS = ["pjm", "caiso", "ercot", "miso", "nyiso", "isone", "spp"]
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
BUCKETS = [("0", 0, 0), ("1-3", 1, 3), ("4-7", 4, 7), ("8-14", 8, 14)]


def iso_config(iso):
    """Locations, weighting, model path and actuals fetch, as the live refresh has them."""
    import precache_forecasts as pf  # the refresh's own table, so nothing drifts
    return pf._ISOS[iso]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def list_archive_days(session, token=None):
    """{archive day: {model key: download url}} from the ensemble-archive releases."""
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    out = {}
    page = 1
    while True:
        r = session.get("https://api.github.com/repos/%s/releases" % ml.REPO,
                        params={"per_page": 100, "page": page}, headers=headers, timeout=30)
        r.raise_for_status()
        rels = r.json()
        for rel in rels:
            if not rel.get("tag_name", "").startswith("ensemble-archive-"):
                continue
            for a in rel.get("assets", []):
                name = a["name"]
                if not (name.startswith("ens_") and name.endswith(".parquet")):
                    continue
                stem = name[len("ens_"):-len(".parquet")]
                ymd, key = stem.split("_", 1)
                day = datetime.strptime(ymd, "%Y%m%d").date()
                out.setdefault(day, {})[key] = a["browser_download_url"]
        if len(rels) < 100:
            break
        page += 1
    return out


def download(url, path, session):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    r = session.get(url, timeout=120)
    r.raise_for_status()
    tmp = path.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(path)
    return path


def observed_weather(locations, session, past_days=45):
    """Observed (analysed) hourly weather for the last past_days days from
    Open-Meteo, one request for all locations, as UTC days:
    {label: {date: {"mean_c", "hi_c", "lo_c", "apparent_hi_c", "dewpoint_c", "wind_kph"}}}."""
    params = {
        "latitude": ",".join("%.4f" % l["lat"] for l in locations),
        "longitude": ",".join("%.4f" % l["lon"] for l in locations),
        "hourly": "temperature_2m,apparent_temperature,dew_point_2m,wind_speed_10m",
        "past_days": past_days, "forecast_days": 1, "timezone": "GMT",
    }
    for attempt in range(4):
        r = session.get(FORECAST_URL, params=params, timeout=60)
        if r.status_code == 429:
            time.sleep(65)
            continue
        r.raise_for_status()
        break
    data = r.json()
    objs = data if isinstance(data, list) else [data]
    today = datetime.now(timezone.utc).date()
    out = {}
    for loc, obj in zip(locations, objs):
        h = obj["hourly"]
        days = {}
        for i, t in enumerate(h["time"]):
            d = date.fromisoformat(t[:10])
            if d >= today:
                continue
            days.setdefault(d, []).append(i)
        rec = {}
        for d, idx in days.items():
            def vals(k):
                return [h[k][i] for i in idx if h[k][i] is not None]
            t = vals("temperature_2m")
            if len(t) < 24:
                continue
            app, dew, wind = vals("apparent_temperature"), vals("dew_point_2m"), vals("wind_speed_10m")
            rec[d] = {"mean_c": sum(t) / len(t), "hi_c": max(t), "lo_c": min(t),
                      "apparent_hi_c": max(app) if app else None,
                      "dewpoint_c": max(dew) if dew else None,
                      "wind_kph": max(wind) if wind else None}  # km/h, Open-Meteo default
        out[loc["label"]] = rec
    return out


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def run_issue(iso, cfg, model, issue, files, actual_gw, obs):
    """All arms for one grid and issue day. Returns a list of row dicts."""
    locations, wavg = cfg["locations"], cfg["weighted_avg_fn"]
    dates = [issue + timedelta(days=k) for k in range(15)]

    seeds = [actual_gw.get((issue - timedelta(days=k)).isoformat()) for k in range(7, 0, -1)]
    seeds = [v * 1000 if v is not None else None for v in seeds]
    recent_f = []
    for k in range(8, 0, -1):
        d = issue - timedelta(days=k)
        c_map = {lab: obs[lab][d]["mean_c"] for lab in obs if d in obs[lab]}
        if c_map:
            recent_f.append(wavg(c_map))

    factor = 1.0
    if iso in level_correction.ENABLED_ISOS:
        past = {lab: {d: v for d, v in recs.items() if d < issue} for lab, recs in obs.items()}
        info = level_correction.compute_factor(model, past, actual_gw, locations, wavg, issue)
        factor = info["factor"]

    per_model = {}
    for key, path in files.items():
        by_member = ml.daily_member_inputs(ml.read_frame(path), iso, dates)
        if not by_member:
            continue
        per_model[key] = ml.ensemble_loads(model, by_member, dates, locations, wavg,
                                           recent_f if len(recent_f) >= 2 else None, seeds)

    rows = []

    def emit(model_key, arm, series, members):
        for d, v in zip(dates, series):
            if v is None:
                continue
            act = actual_gw.get(d.isoformat())
            rows.append({"iso": iso, "issue": issue.isoformat(), "date": d.isoformat(),
                         "lead": (d - issue).days, "model": model_key, "arm": arm,
                         "members": members, "level_factor": round(factor, 4),
                         "load_gw": round(v * factor / 1000, 3),
                         "actual_gw": act})

    for key, r in per_model.items():
        emit(key, "member_avg", r["member_avg_mw"], r["members"])
        emit(key, "mean_weather", r["mean_weather_mw"], r["members"])
        emit(key, "control", r["control_mw"], 1)
    if per_model:
        n = len(dates)
        total = sum(r["members"] for r in per_model.values())
        emit("pooled", "member_avg", ml.pool(per_model, "member_avg_mw", n), total)
        emit("pooled", "mean_weather", ml.pool(per_model, "mean_weather_mw", n), total)
    return rows


def summarise(rows):
    """Per grid, model, arm and lead bucket: days scored, MAPE, bias (GW), and
    the mean member_avg - mean_weather difference (GW) over every forecast day,
    scored or not."""
    from collections import defaultdict

    def bucket(lead):
        for name, lo, hi in BUCKETS:
            if lo <= lead <= hi:
                return name
        return None

    score = defaultdict(list)
    for r in rows:
        if r["actual_gw"] is None:
            continue
        b = bucket(r["lead"])
        e = r["load_gw"] - r["actual_gw"]
        score[(r["iso"], r["model"], r["arm"], b)].append((abs(e) / r["actual_gw"] * 100, e))
    out = {"scores": [], "gap": []}
    for (iso, model, arm, b), errs in sorted(score.items()):
        out["scores"].append({"iso": iso, "model": model, "arm": arm, "leads": b, "days": len(errs),
                              "mape": round(sum(x for x, _ in errs) / len(errs), 3),
                              "bias_gw": round(sum(e for _, e in errs) / len(errs), 3)})

    pair = defaultdict(dict)
    for r in rows:
        if r["model"] == "pooled":
            pair[(r["iso"], r["issue"], r["lead"])][r["arm"]] = r["load_gw"]
    gaps = defaultdict(list)
    for (iso, _issue, lead), arms in pair.items():
        if "member_avg" in arms and "mean_weather" in arms:
            gaps[(iso, bucket(lead))].append(arms["member_avg"] - arms["mean_weather"])
    for (iso, b), g in sorted(gaps.items()):
        out["gap"].append({"iso": iso, "leads": b, "days": len(g),
                           "mean_gw": round(sum(g) / len(g), 3),
                           "min_gw": round(min(g), 3), "max_gw": round(max(g), 3)})
    return out


def render(summary, issues, rows):
    lines = ["# Load averaged over ensemble members: backtest", ""]
    lines.append("Issue days in the archive: %s." % ", ".join(d.isoformat() for d in issues))
    scored = sum(1 for r in rows if r["actual_gw"] is not None and r["lead"] >= 1
                 and r["model"] == "pooled" and r["arm"] == "member_avg")
    lines.append("Scored grid-days at leads 1-14 (pooled): %d." % scored)
    lines.append("")
    lines.append("## Member average minus mean weather, pooled (GW, all forecast days)")
    lines.append("")
    lines.append("| Grid | Leads | Days | Mean | Min | Max |")
    lines.append("|---|---|---|---|---|---|")
    for g in summary["gap"]:
        lines.append("| %s | %s | %d | %+.2f | %+.2f | %+.2f |" % (
            g["iso"].upper(), g["leads"], g["days"], g["mean_gw"], g["min_gw"], g["max_gw"]))
    lines.append("")
    lines.append("## Scores where the actual is in (MAPE %, bias GW)")
    lines.append("")
    lines.append("| Grid | Ensemble | Arm | Leads | Days | MAPE | Bias |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in summary["scores"]:
        lines.append("| %s | %s | %s | %s | %d | %.2f | %+.2f |" % (
            s["iso"].upper(), s["model"], s["arm"], s["leads"], s["days"], s["mape"], s["bias_gw"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--isos", default=",".join(ISOS))
    ap.add_argument("--out", default="results/member_average")
    ap.add_argument("--archive-dir", default="api_cache/ensemble_members")
    args = ap.parse_args(argv)

    from temperature_modeling.pjm_load import load_load_model

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "temperature-modeling-member-backtest/1.0"

    archive = list_archive_days(session, os.environ.get("GITHUB_TOKEN"))
    issues = sorted(archive)
    log.info("archive days: %s", [d.isoformat() for d in issues])
    if not issues:
        log.error("no archived member files found")
        return 1
    files_by_day = {}
    for day in issues:
        files_by_day[day] = {
            key: download(url, Path(args.archive_dir) / ("ens_%s_%s.parquet" % (day.strftime("%Y%m%d"), key)), session)
            for key, url in archive[day].items() if key in ml.MODEL_KEYS}

    today = datetime.now(timezone.utc).date()
    lookback = (today - issues[0]).days + level_correction.LOOKBACK_DAYS + 2
    rows = []
    for iso in [i.strip() for i in args.isos.split(",") if i.strip()]:
        cfg = iso_config(iso)
        model = load_load_model(cfg["model_path"])
        if model is None:
            log.error("%s: no model at %s", iso.upper(), cfg["model_path"])
            continue
        try:
            actual_gw = cfg["comparison_fn"](session, lookback_days=lookback).get("actual", {})
        except Exception:
            log.exception("%s: actuals fetch failed", iso.upper())
            actual_gw = {}
        try:
            obs = observed_weather(cfg["locations"], session, past_days=min(lookback + 9, 92))
        except Exception:
            log.exception("%s: observed weather fetch failed", iso.upper())
            obs = {}
        for issue in issues:
            t0 = time.time()
            got = run_issue(iso, cfg, model, issue, files_by_day[issue], actual_gw, obs)
            rows.extend(got)
            log.info("%s %s: %d rows, %d scored, %.1fs", iso.upper(), issue, len(got),
                     sum(r["actual_gw"] is not None for r in got), time.time() - t0)
        time.sleep(2)

    with open(out / "forecasts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["iso"])
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render(summary, issues, rows), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
