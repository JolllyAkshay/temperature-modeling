"""
Does adding Google DeepMind's WeatherNext 2 to the weather blend cut load error?

Same method as ``backtest_weather_blend.py`` (and its cached archive pulls):
for each grid the load forecast is replayed over the last ``--max-days`` of
its held-out window, fed the temperatures each weather model actually
forecast 1 to 7 days ahead (Open-Meteo's previous-runs archive), and scored
against realized load. WeatherNext 2 comes in as its ensemble mean,
``google_weathernext2_ensemble_mean``, which that archive has kept since
mid-2026, so only days it covers at every location are scored.

Arms, all with the same load model and days:

* ``best_match``          GFS/HRRR alone (the forecast before Dec 20)
* ``live_blend``          today's blend: best_match + ECMWF IFS + AIFS + GEM,
                          at the weights now in ``weather_blend.BLEND_WEIGHTS``
* ``refit_without_wn2``   those four, weights refitted on the first half
* ``wn2`` / ``wn2_bc``    WeatherNext 2 alone, raw and bias-corrected
* ``live_plus_wn2``       live weights + bias-corrected WN2 at weight 1.0
* ``refit_with_wn2``      all five, weights refitted on the first half

Weights (1 / mean squared error of the grid-weighted daily mean temperature
against ERA5) and WN2's bias (its mean, high and low minus ERA5's, all grids
and leads pooled) come from the first half of each window; arms are scored
on the second half. Comparing ``refit_with_wn2`` with ``refit_without_wn2``
separates the effect of adding WN2 from the effect of refitting.

Usage:
    python backtest_weathernext2.py
    python backtest_weathernext2.py --iso pjm --max-calls 800
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import timedelta
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "src"))

import backtest_weather_blend as bt  # noqa: E402
from temperature_modeling import weather_blend as wb  # noqa: E402

WN2 = "google_weathernext2_ensemble_mean"
WN2_BC = WN2 + "_bc"
OUT_DIR = _HERE / "results" / "weathernext2"
LEADS = range(1, bt.MAX_LEAD + 1)


def covered(prep, model, d):
    """True when ``model`` has every lead for the 7-day horizon issued the
    day before ``d``, at every location."""
    for loc in prep["cfg"]["locations"]:
        per = prep["wx"][loc["label"]].get(model)
        if not per:
            return False
        for i in range(bt.MAX_LEAD):
            if per.get(i + 1, {}).get(d + timedelta(days=i)) is None:
                return False
    return True


def fit_bias(preps, model, days_by_iso):
    """Mean (model - ERA5) of daily (mean, max, min), deg C, pooled over
    grids, locations, leads and the given days."""
    errs = ([], [], [])
    for iso, p in preps.items():
        days = set(days_by_iso[iso])
        for loc in p["cfg"]["locations"]:
            per = p["wx"][loc["label"]].get(model) or {}
            truth = p["era5"][loc["label"]]
            for k in LEADS:
                for d, st in per.get(k, {}).items():
                    if d in days and d in truth:
                        for i in range(3):
                            errs[i].append(st[i] - truth[d][i])
    return tuple(round(statistics.mean(e), 3) if e else 0.0 for e in errs)


def add_corrected(prep, model, bias, name):
    for loc in prep["cfg"]["locations"]:
        per = prep["wx"][loc["label"]].get(model)
        if per:
            prep["wx"][loc["label"]][name] = {
                k: {d: tuple(st[i] - bias[i] for i in range(3)) for d, st in by.items()}
                for k, by in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", action="append", default=None)
    ap.add_argument("--max-days", type=int, default=150)
    ap.add_argument("--per-hour", type=int, default=3000)
    ap.add_argument("--max-calls", type=int, default=4500)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = bt.Client(per_hour=args.per_hour, max_calls=args.max_calls)
    live = [m for m in wb.BLEND_MODELS if m not in wb.ENSEMBLE_MEAN_MODELS]
    models = live + [WN2]

    preps, notes = {}, []
    try:
        for iso in args.iso or bt.ALL_ISOS:
            if not (_HERE / "api_cache" / ("%s_load_training.json" % iso)).exists():
                notes.append("%s: no training/actuals file, skipped" % iso)
                continue
            preps[iso] = bt.prepare_iso(client, iso, models, args.max_days)
    except bt.DailyLimit as exc:
        notes.append("Stopped during %s (Open-Meteo limit or run budget); rerun to resume (%s)"
                     % (iso, str(exc)[:120]))
        print(notes[-1], flush=True)

    # Score only days WN2 covers, so every arm sees the same days.
    halves, coverage = {}, {}
    for iso, p in list(preps.items()):
        days = [d for d in p["test"] if covered(p, WN2, d)]
        coverage[iso] = {"window": [str(p["test"][0]), str(p["test"][-1])],
                         "window_days": len(p["test"]), "wn2_days": len(days),
                         "first_wn2_day": str(days[0]) if days else None}
        if len(days) < 20:
            notes.append("%s: only %d days with WeatherNext 2 at every location, skipped"
                         % (iso, len(days)))
            del preps[iso]
            continue
        p["test"] = days
        mid = len(days) // 2
        halves[iso] = (days[:mid], days[mid:])

    if not preps:
        summary = {"notes": notes, "coverage": coverage, "grids": {}}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    bias_c = fit_bias(preps, WN2, {i: h[0] for i, h in halves.items()})
    other_bias = {m: fit_bias(preps, m, {i: h[0] for i, h in halves.items()})
                  for m in [bt.BASE] + live}
    for p in preps.values():
        add_corrected(p, WN2, bias_c, WN2_BC)

    single = {m: {m: 1.0} for m in [bt.BASE] + live + [WN2, WN2_BC]}
    first_errs = [bt.weather_errors(dict(p, test=halves[i][0]), single) for i, p in preps.items()]
    w_without = bt.fit_weights(first_errs, [bt.BASE] + live)
    w_with = bt.fit_weights(first_errs, [bt.BASE] + live + [WN2_BC])
    live_w = {m: wb.BLEND_WEIGHTS.get(m, 1.0) for m in [bt.BASE] + live}

    arms = {
        bt.BASE: {bt.BASE: 1.0},
        "live_blend": live_w,
        "refit_without_wn2": w_without,
        "wn2": {WN2: 1.0},
        "wn2_bc": {WN2_BC: 1.0},
        "live_plus_wn2": dict(live_w, **{WN2_BC: 1.0}),
        "refit_with_wn2": w_with,
    }

    summary = {
        "models": [bt.BASE] + live + [WN2],
        "live_weights": live_w,
        "weights_without_wn2": w_without,
        "weights_with_wn2": w_with,
        "wn2_bias_c_mean_max_min": bias_c,
        "wn2_bias_f_mean_max_min": [round(b * 9 / 5, 2) for b in bias_c],
        "other_bias_c_mean_max_min": other_bias,
        "coverage": coverage, "notes": notes, "grids": {},
        "weighted_calls_used_this_run": round(client.used),
    }
    for iso, p in preps.items():
        first, second = halves[iso]
        werr = bt.weather_errors(dict(p, test=second), arms)
        load2 = bt.replay(p, arms, second)
        g = {"scored_half": [str(second[0]), str(second[-1])], "n_days": len(second),
             "weather_mae_f": {}, "load_second_half": {}}
        for a in arms:
            g["weather_mae_f"][a] = {str(k): (round(statistics.mean(abs(e) for _, e in v), 2)
                                              if v else None) for k, v in werr[a].items()}
            g["load_second_half"][a] = {str(k): bt.metrics(v) for k, v in load2[a].items()}
        summary["grids"][iso] = g

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                          encoding="utf-8")
    write_report(summary, out_dir / "report.txt")
    print((out_dir / "report.txt").read_text(encoding="utf-8"))


def _avg_mape(by):
    vals = [by[str(k)]["mape"] for k in LEADS if by.get(str(k))]
    return statistics.mean(vals) if len(vals) == len(LEADS) else None


def write_report(s, path):
    L = ["WeatherNext 2 in the weather blend: backtest, leads 1-%d" % bt.MAX_LEAD,
         "Live weights: %s" % s["live_weights"],
         "Refit without WN2: %s" % s["weights_without_wn2"],
         "Refit with WN2 (bias-corrected): %s" % s["weights_with_wn2"],
         "WN2 bias vs ERA5, F (mean, high, low): %s" % s["wn2_bias_f_mean_max_min"]]
    for n in s["notes"]:
        L.append("NOTE: " + n)
    L.append("")
    L.append("Coverage: %s" % json.dumps(s["coverage"]))
    L.append("")
    L.append("Load MAPE %, second half, average of leads 1-7, by arm")
    arms = list(next(iter(s["grids"].values()))["load_second_half"]) if s["grids"] else []
    L.append("%-6s %5s  %s" % ("grid", "days", "  ".join("%-18s" % a for a in arms)))
    for iso, g in s["grids"].items():
        cells = []
        for a in arms:
            m = _avg_mape(g["load_second_half"][a])
            cells.append("%-18s" % ("%.3f" % m if m is not None else "-"))
        L.append("%-6s %5d  %s" % (iso, g["n_days"], "  ".join(cells)))
    L.append("")
    L.append("Load MAPE % by lead, second half")
    for iso, g in s["grids"].items():
        L.append("  %s  (%s .. %s)" % (iso.upper(), *g["scored_half"]))
        for a, by in g["load_second_half"].items():
            row = ["%.2f" % by[str(k)]["mape"] if by.get(str(k)) else "  -  " for k in LEADS]
            L.append("    %-20s %s  n=%s" % (a, " ".join("%6s" % r for r in row),
                                             (by.get("1") or {}).get("n")))
    L.append("")
    L.append("Weather: grid-weighted daily mean temperature MAE vs ERA5 (F), second half")
    for iso, g in s["grids"].items():
        L.append("  %s" % iso.upper())
        for a, by in g["weather_mae_f"].items():
            L.append("    %-20s %s" % (a, " ".join("%6s" % (by[str(k)] if by.get(str(k)) is not None
                                                           else "-") for k in LEADS)))
    L.append("")
    L.append("Same load model and same days in every arm, so differences are fair; absolute")
    L.append("levels are optimistic (live models were fit on data overlapping the window).")
    L.append("Leads 8-15 not scored: the previous-runs archive keeps WN2 only to day 7.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
