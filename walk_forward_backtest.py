"""
Walk-forward load forecast backtest: retrain every month, score only unseen days.

The live models were fit on every row of their training files, test window
included, so backtest_forecast_skill.py overstates their accuracy. This
script gives the honest figure, and tests a fix for the low bias that load
growth causes.

For each ISO, over the same test window and issue dates as
backtest_forecast_skill.py --source gefs:

  static     the same model class and features, fit once on the days before
             the test window (the "refit" of train_long_lead_model.py)
  monthly    refit at the start of every calendar month on every day before
             it, so a forecast issued in month M comes from a model that has
             seen load up to the end of month M-1 and nothing later
  static_lc, monthly_lc
             the same, with a level correction: every lead of a forecast
             issued on day t is multiplied by actual / predicted load over
             the days in t-27 .. t that the model was not trained on
             (one-day-ahead predictions from observed temperatures and
             observed load). With fewer than 7 such days there is no
             correction. This only uses load known by day t.

All four go through the same recursive replay as production, with load lags
seeded from observed load up to the issue date. Weather: the GEFS ensemble
mean ("avg"), the GEFS control run ("c00", the closest to production's single
GFS run) and observed temperatures ("obs").

The replay gives the model temperatures only, but the model was trained with
apparent temperature, dewpoint and wind too, and production passes Open-Meteo
forecasts of them. Left out, they read as 0 (no wind, no dewpoint
depression). "obs_full" replays observed temperatures plus the observed
apparent temperature, dewpoint and wind from the training file, which shows
how much of the error and bias comes from the backtest leaving them out. A
one-day-ahead check scores the same both ways without any recursion.

Nothing here touches the live forecast or the Space.

    python walk_forward_backtest.py --iso all --issue-stride 2 \
        --out-dir results/forecast_skill/walk_forward
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import date, timedelta
from pathlib import Path

import requests

import backtest_forecast_skill as bt
import train_long_lead_model as tl

VARIANTS = ["static", "static_lc", "monthly", "monthly_lc"]
LC_WINDOW = 28
LC_MIN_DAYS = 7


def _month_start(d):
    return date(d.year, d.month, 1)


def _fit(cls, obs, cutoff):
    """Model fit on every observation strictly before cutoff."""
    m = cls()
    m.fit([o for o in obs if o.date < cutoff])
    return m


def _level_factor(model, train_end, t, obs_by_date, feats_by_date):
    """actual / predicted over the unseen days in t-27 .. t (1.0 if too few)."""
    days = [t - timedelta(days=k) for k in range(LC_WINDOW)]
    days = [d for d in days if d > train_end and d in obs_by_date
            and obs_by_date[d].load_lag7_mw is not None]
    if len(days) < LC_MIN_DAYS:
        return 1.0
    pred = model.predict([feats_by_date[d] for d in days])
    act = sum(obs_by_date[d].actual_load_mw for d in days)
    return act / sum(pred)


def _extras_fn(rows, locations):
    """Observed apparent temp, dewpoint and wind, as production passes them."""
    by_date = {date.fromisoformat(r["date"]): r for r in rows}

    def f_to_c(v):
        return None if v is None else (v - 32.0) * 5.0 / 9.0

    def fn(dates):
        out = {"forecast_apparent_hi_c": {}, "forecast_dewpoint_c": {},
               "forecast_wind_kph": {}}
        for loc in locations:
            lbl = loc["label"]
            rs = [by_date.get(d, {}) for d in dates]
            out["forecast_apparent_hi_c"][lbl] = [f_to_c(r.get("apparent_hi_f")) for r in rs]
            out["forecast_dewpoint_c"][lbl] = [f_to_c(r.get("dewpoint_hi_f")) for r in rs]
            out["forecast_wind_kph"][lbl] = [
                None if r.get("wind_speed_mph") is None else r["wind_speed_mph"] / 0.621371
                for r in rs]
        return out
    return fn


def missing_inputs_check(models_by_day, obs_by_date, days):
    """One-day-ahead MAPE and bias with and without apparent temp, dewpoint, wind."""
    from dataclasses import replace
    from temperature_modeling.pjm_load import _obs_to_features

    out = {}
    for label, strip in (("with", False), ("without", True)):
        errs, pcts = [], []
        for d in days:
            o = obs_by_date.get(d)
            if o is None or o.load_lag7_mw is None:
                continue
            if strip:
                o = replace(o, apparent_hi_f=None, dewpoint_hi_f=None, wind_speed_mph=None)
            p = models_by_day(d).predict([_obs_to_features(o)])[0]
            errs.append(p - o.actual_load_mw)
            pcts.append(abs(p - o.actual_load_mw) / o.actual_load_mw)
        out[label] = {"mape_pct": 100 * statistics.fmean(pcts),
                      "bias_mw": statistics.fmean(errs), "n": len(errs)}
    return out


def score_iso(iso, max_lead, refresh, session, issue_stride, gefs_points, workers):
    from temperature_modeling.pjm_load import _obs_to_features

    ctx = bt.load_inputs(iso, max_lead, refresh, session, source="gefs",
                         issue_stride=issue_stride, gefs_points=gefs_points,
                         gefs_workers=workers)
    rows = json.loads(Path(bt._iso_config(iso)["training"]).read_text(encoding="utf-8"))
    cls = type(ctx["model"])
    obs = tl._observations(rows, True)
    obs_by_date = {o.date: o for o in obs}
    feats_by_date = {o.date: _obs_to_features(o) for o in obs}

    test_start = ctx["test_dates"][0]
    issue_dates = ctx["issue_dates"]

    # Issue date t uses load up to t. The static model is fit before the
    # first issue date; each monthly model on every day before its month.
    static_cut = issue_dates[0]
    print("  Fitting static model on days before %s ..." % static_cut, flush=True)
    static = _fit(cls, obs, static_cut)
    months = sorted({_month_start(t) for t in issue_dates})
    monthly = {}
    for m in months:
        cut = max(m, static_cut)
        print("  Fitting monthly model on days before %s ..." % cut, flush=True)
        monthly[m] = _fit(cls, obs, cut)

    def model_for(variant, t):
        if variant.startswith("static"):
            return static, static_cut - timedelta(days=1)
        m = _month_start(t)
        return monthly[m], max(m, static_cut) - timedelta(days=1)

    factors = {}
    for v in ("static_lc", "monthly_lc"):
        for t in issue_dates:
            model, train_end = model_for(v, t)
            factors[(v, t)] = _level_factor(model, train_end, t, obs_by_date,
                                            feats_by_date)

    check = missing_inputs_check(lambda d: model_for("monthly", d)[0], obs_by_date,
                                 [d for d in ctx["test_dates"] if d > static_cut])
    print("  One-day check, monthly models: MAPE %.2f%% / bias %+.0f MW with apparent"
          " temp, dewpoint and wind; %.2f%% / %+.0f MW without"
          % (check["with"]["mape_pct"], check["with"]["bias_mw"],
             check["without"]["mape_pct"], check["without"]["bias_mw"]), flush=True)

    actual = ctx["actual"]
    result = {"iso": iso, "test_start": str(test_start),
              "test_end": str(ctx["test_dates"][-1]),
              "n_issue_dates": len(issue_dates), "n_monthly_models": len(months),
              "level_factor_mean": {v: statistics.fmean(factors[(v, t)] for t in issue_dates)
                                    for v in ("static_lc", "monthly_lc")},
              "missing_inputs_check": check, "weather": {}}

    weather = tl._weather_sets(ctx, max_lead, refresh, gefs_points, workers)
    weather["obs_full"] = weather["obs"]
    extras = _extras_fn(rows, ctx["locations"])

    for wname, wx in weather.items():
        extra = extras if wname == "obs_full" else None
        preds = {"static": {}, "monthly": {}}
        rec = []
        bt._replay(issue_dates, wx, ctx["locations"], ctx["wavg"], static, actual,
                   max_lead, True, ctx["blend_analysis"], records=rec, extra_inputs=extra)
        preds["static"] = {(t, L): p for t, L, p in rec}
        for m in months:
            rec = []
            ids = [t for t in issue_dates if _month_start(t) == m]
            bt._replay(ids, wx, ctx["locations"], ctx["wavg"], monthly[m], actual,
                       max_lead, True, ctx["blend_analysis"], records=rec,
                       extra_inputs=extra)
            preds["monthly"].update({(t, L): p for t, L, p in rec})
        preds["static_lc"] = {k: p * factors[("static_lc", k[0])]
                              for k, p in preds["static"].items()}
        preds["monthly_lc"] = {k: p * factors[("monthly_lc", k[0])]
                               for k, p in preds["monthly"].items()}

        keys = set.intersection(*(set(p) for p in preds.values()))
        keys = {k for k in keys if (k[0] + timedelta(days=k[1])) in actual}
        by_lead = {}
        for lead in range(1, max_lead + 1):
            ks = sorted(k for k in keys if k[1] == lead)
            if not ks:
                continue
            act = [actual[t + timedelta(days=lead)] for t, _ in ks]
            row = {"n": len(ks), "mean_load_mw": statistics.fmean(act)}
            for v in VARIANTS:
                err = [preds[v][k] - a for k, a in zip(ks, act)]
                row[v] = {
                    "mape_pct": 100 * statistics.fmean(abs(e) / a for e, a in zip(err, act)),
                    "bias_mw": statistics.fmean(err),
                }
            by_lead[lead] = row
        result["weather"][wname] = by_lead
    return result


def _band(bl, v, leads, key):
    vals = [bl[L][v][key] for L in leads if L in bl]
    return statistics.fmean(vals) if vals else float("nan")


def print_report(results, max_lead):
    print("\n" + "=" * 78)
    print("One-day-ahead check, monthly models, observed inputs: MAPE % (bias GW)")
    print("=" * 78)
    print("%-7s%24s%24s" % ("ISO", "with app/dew/wind", "without"))
    for r in results:
        c = r["missing_inputs_check"]
        print("%-7s%24s%24s" % (r["iso"].upper(),
              "%.2f (%+.2f)" % (c["with"]["mape_pct"], c["with"]["bias_mw"] / 1000),
              "%.2f (%+.2f)" % (c["without"]["mape_pct"], c["without"]["bias_mw"] / 1000)))
    bands = (("day 1", [1]), ("days 2-7", list(range(2, 8))),
             ("days 8-15", list(range(8, max_lead + 1))))
    for wname, title in (("avg", "GEFS ensemble mean"), ("c00", "GEFS control run"),
                         ("obs", "observed temps (perfect forecast)"),
                         ("obs_full", "observed temps plus apparent temp, dewpoint, wind")):
        for bname, leads in bands:
            print("\n" + "=" * 78)
            print("%s, weather = %s: MAPE %%  (bias GW)" % (bname, title))
            print("=" * 78)
            print("%-7s" % "ISO" + "".join("%17s" % v for v in VARIANTS))
            for r in results:
                bl = r["weather"].get(wname, {})
                if not bl:
                    continue
                print("%-7s" % r["iso"].upper() + "".join(
                    "%17s" % ("%6.2f (%+5.2f)" % (_band(bl, v, leads, "mape_pct"),
                                                  _band(bl, v, leads, "bias_mw") / 1000))
                    for v in VARIANTS))

    for r in results:
        bl = r["weather"].get("c00", {})
        print("\n%s by lead, GEFS control run: MAPE %% (bias GW); %d monthly models;"
              " mean level factor static %.3f, monthly %.3f"
              % (r["iso"].upper(), r["n_monthly_models"],
                 r["level_factor_mean"]["static_lc"], r["level_factor_mean"]["monthly_lc"]))
        print("%-5s" % "lead" + "".join("%17s" % v for v in VARIANTS))
        for L in range(1, max_lead + 1):
            if L in bl:
                print("%-5d" % L + "".join(
                    "%17s" % ("%6.2f (%+5.2f)" % (bl[L][v]["mape_pct"], bl[L][v]["bias_mw"] / 1000))
                    for v in VARIANTS))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso", action="append", default=None)
    ap.add_argument("--max-lead", type=int, default=15)
    ap.add_argument("--issue-stride", type=int, default=2)
    ap.add_argument("--gefs-workers", type=int, default=6)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out-dir", default="results/forecast_skill/walk_forward")
    args = ap.parse_args()

    isos = args.iso or ["all"]
    if "all" in isos:
        isos = list(bt._ALL_ISOS)
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})
    gefs_points = sorted({(loc["lat"], loc["lon"])
                          for iso in isos for loc in bt._iso_locations(iso)})

    results = [score_iso(iso, args.max_lead, args.refresh, session, args.issue_stride,
                         gefs_points, args.gefs_workers) for iso in isos]
    print_report(results, args.max_lead)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(
        {"issue_stride": args.issue_stride, "level_window_days": LC_WINDOW,
         "results": results}, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
