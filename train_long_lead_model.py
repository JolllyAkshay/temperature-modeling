"""
Train and backtest a days 8 to 15 load model that does not use recent load.

The deployed models feed their own earlier predictions back in as "yesterday's
load" and "last week's load". By day 15 those inputs are 14 days of the
model's own guesses, and diagnose_forecast_bias.py showed that feedback adds
most of the low bias at long leads. This script trains, per ISO, the same
model class on the same weather and calendar features with the three load
lag features always empty, and scores it on the same held-out test window and
issue dates as backtest_forecast_skill.py --source gefs.

Variants scored per (issue date, lead):

  deployed   the model on the Space, load lags seeded from observed load
             up to the issue date and then fed by its own predictions
  refit      the same class and features, refit here on the first 80% of
             days only (the honest baseline: for ERCOT and MISO the deployed
             model was fit on every day, test window included)
  nolag      the new model: refit on the first 80%, load lags always empty
  hybrid     deployed for days 1 to 7, nolag for days 8 to 15
  hybrid_refit  refit for days 1 to 7, nolag for days 8 to 15

It also reports a fit-window check: each model's one-day-ahead error with
observed inputs on the training days and on the test days, which shows
whether the deployed model saw the test days when it was fit.

Each is scored with three weather inputs: the GEFS ensemble mean ("avg"), the
GEFS control run ("c00"), and observed temperatures ("obs", a perfect
forecast). Nothing here touches the live forecast: the new model is written
to the output folder only.

    python train_long_lead_model.py --iso all --issue-stride 2 \
        --out-dir results/forecast_skill/long_lead
"""
from __future__ import annotations

import argparse
import json
import pickle
import statistics
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests

import backtest_forecast_skill as bt
from temperature_modeling.models import LoadObservation

LOAD_LAG_COLS = (31, 32, 33)     # load_lag1_mw, load_lag7_mw, rolling7_load_mw
VARIANTS = ["deployed", "refit", "nolag", "hybrid", "hybrid_refit"]
SWITCH_LEAD = 8


class _DropLoadLags:
    """Wraps a fitted regressor so the load lag columns are always empty.

    The model was trained with them empty (0.0, the missing sentinel), so
    whatever the recursion puts there at forecast time is ignored.
    """

    def __init__(self, inner):
        self._inner = inner

    def predict(self, X, *args, **kwargs):
        X = np.array(X, dtype=float, copy=True)
        X[:, list(LOAD_LAG_COLS)] = 0.0
        return self._inner.predict(X, *args, **kwargs)

    def __getattr__(self, name):
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _observations(rows, with_load_lags):
    """LoadObservation list from training-json rows, sorted by date."""
    rows = sorted(rows, key=lambda r: r["date"])
    load = {date.fromisoformat(r["date"]): r["actual_load_mw"] for r in rows}
    obs = []
    for r in rows:
        d = date.fromisoformat(r["date"])
        l1 = l7 = r7 = None
        if with_load_lags:
            l1 = load.get(d - timedelta(days=1))
            l7 = load.get(d - timedelta(days=7))
            vals = [load.get(d - timedelta(days=k)) for k in range(1, 8)]
            vals = [v for v in vals if v is not None]
            r7 = sum(vals) / len(vals) if vals else None
        obs.append(LoadObservation(
            date=d, hdd=r["hdd"], cdd=r["cdd"],
            avg_temp_f=r["avg_temp_f"], hi_temp_f=r["hi_temp_f"],
            lo_temp_f=r["lo_temp_f"], actual_load_mw=r["actual_load_mw"],
            is_weekend=r["is_weekend"], day_of_week=r["day_of_week"],
            is_holiday=r["is_holiday"], day_of_year=r["day_of_year"],
            temp_lag1_f=r.get("temp_lag1_f"), temp_lag2_f=r.get("temp_lag2_f"),
            temp_lag7_f=r.get("temp_lag7_f"), rolling7_avg_f=r.get("rolling7_avg_f"),
            apparent_hi_f=r.get("apparent_hi_f"), dewpoint_hi_f=r.get("dewpoint_hi_f"),
            wind_speed_mph=r.get("wind_speed_mph"),
            load_lag1_mw=l1, load_lag7_mw=l7, rolling7_load_mw=r7,
        ))
    return obs


def train_models(ctx, rows):
    """(refit, nolag) fit on the training days only."""
    cls = type(ctx["model"])
    train = set(ctx["train_dates"])

    refit = cls()
    refit.fit([o for o in _observations(rows, True) if o.date in train])

    nolag = cls()
    nolag.fit([o for o in _observations(rows, False) if o.date in train])
    for attr in ("_model", "_model_p10", "_model_p90"):
        inner = getattr(nolag, attr, None)
        if inner is not None:
            setattr(nolag, attr, _DropLoadLags(inner))
    return refit, nolag


def fit_window_check(ctx, rows, refit):
    """One-day-ahead MAPE with observed inputs, on the training days and on the
    test days, for the deployed model and the 80% refit.

    A model fit only on the training days scores clearly worse on the test
    days. A model whose test-day error is as small as its training-day error
    has most likely seen the test days when it was fit.
    """
    from temperature_modeling.pjm_load import _obs_to_features

    obs = _observations(rows, True)
    train, test = set(ctx["train_dates"]), set(ctx["test_dates"])
    out = {}
    for name, m in (("deployed", ctx["model"]), ("refit", refit)):
        for split, days in (("train", train), ("test", test)):
            sel = [o for o in obs if o.date in days and o.load_lag7_mw is not None]
            pred = m.predict([_obs_to_features(o) for o in sel])
            out["%s_%s_mape_pct" % (name, split)] = 100 * statistics.fmean(
                abs(p - o.actual_load_mw) / o.actual_load_mw for p, o in zip(pred, sel))
    return out


def _weather_sets(ctx, max_lead, refresh, gefs_points, workers):
    """{name: wx} for GEFS mean (already in ctx), GEFS control, observed."""
    wx = ctx["wx"]
    labels = [loc["label"] for loc in ctx["locations"]]
    sets = {"avg": wx}

    print("  Fetching GEFS member c00 ...", flush=True)
    runs = bt._gefs_fetch_runs(ctx["issue_dates"], gefs_points, max_lead,
                               refresh, workers, "c00")
    ctl = {}
    for loc in ctx["locations"]:
        p = (loc["lat"], loc["lon"])
        ctl[loc["label"]] = {"analysis": wx[loc["label"]]["analysis"]}
        for lead in range(1, max_lead + 1):
            ctl[loc["label"]][lead] = {
                init + timedelta(days=lead): run[p][lead]
                for init, run in runs.items() if lead in run.get(p, {})
            }
    sets["c00"] = ctl

    obs = {}
    for l in labels:
        an = wx[l]["analysis"]
        obs[l] = {lead: an for lead in range(1, max_lead + 1)}
        obs[l]["analysis"] = an
    sets["obs"] = obs
    return sets


def _replay_records(ctx, wx, model, max_lead):
    rec = []
    bt._replay(ctx["issue_dates"], wx, ctx["locations"], ctx["wavg"], model,
               ctx["actual"], max_lead, True, ctx["blend_analysis"], records=rec)
    return {(t, lead): p for t, lead, p in rec}


def score_iso(iso, max_lead, refresh, session, issue_stride, gefs_points, workers,
              out_dir):
    ctx = bt.load_inputs(iso, max_lead, refresh, session, source="gefs",
                         issue_stride=issue_stride, gefs_points=gefs_points,
                         gefs_workers=workers)
    cfg = bt._iso_config(iso)
    rows = json.loads(Path(cfg["training"]).read_text(encoding="utf-8"))

    print("  Training refit and no-load-lag models on %d days (%s .. %s) ..."
          % (len(ctx["train_dates"]), ctx["train_dates"][0], ctx["train_dates"][-1]),
          flush=True)
    refit, nolag = train_models(ctx, rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / ("%s_long_lead_model.pkl" % iso), "wb") as f:
        pickle.dump(nolag, f)

    check = fit_window_check(ctx, rows, refit)
    print("  Fit-window check (observed inputs, MAPE %%): deployed train %.2f / test %.2f,"
          " refit train %.2f / test %.2f"
          % (check["deployed_train_mape_pct"], check["deployed_test_mape_pct"],
             check["refit_train_mape_pct"], check["refit_test_mape_pct"]), flush=True)

    models = {"deployed": ctx["model"], "refit": refit, "nolag": nolag}
    actual = ctx["actual"]
    result = {"iso": iso, "test_start": str(ctx["test_dates"][0]),
              "test_end": str(ctx["test_dates"][-1]),
              "n_issue_dates": len(ctx["issue_dates"]), "fit_window_check": check,
              "weather": {}}

    for wname, wx in _weather_sets(ctx, max_lead, refresh, gefs_points, workers).items():
        preds = {name: _replay_records(ctx, wx, m, max_lead) for name, m in models.items()}
        # Score every variant on the same (issue, lead) pairs.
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
                if v == "hybrid":
                    src = "deployed" if lead < SWITCH_LEAD else "nolag"
                elif v == "hybrid_refit":
                    src = "refit" if lead < SWITCH_LEAD else "nolag"
                else:
                    src = v
                pr = [preds[src][k] for k in ks]
                err = [p - a for p, a in zip(pr, act)]
                row[v] = {
                    "mape_pct": 100 * statistics.fmean(abs(e) / a for e, a in zip(err, act)),
                    "bias_mw": statistics.fmean(err),
                }
            by_lead[lead] = row
        result["weather"][wname] = by_lead
    return result


def _band(by_lead, variant, leads, key):
    vals = [by_lead[L][variant][key] for L in leads if L in by_lead]
    return statistics.fmean(vals) if vals else float("nan")


def print_report(results, max_lead):
    print("\n" + "=" * 78)
    print("Fit-window check: one-day-ahead MAPE %, observed inputs")
    print("(test error close to training error = the model saw the test days)")
    print("=" * 78)
    print("%-7s%16s%16s%16s%16s" % ("ISO", "deployed train", "deployed test",
                                    "refit train", "refit test"))
    for r in results:
        c = r["fit_window_check"]
        print("%-7s%16.2f%16.2f%16.2f%16.2f" % (
            r["iso"].upper(), c["deployed_train_mape_pct"], c["deployed_test_mape_pct"],
            c["refit_train_mape_pct"], c["refit_test_mape_pct"]))
    late = list(range(SWITCH_LEAD, max_lead + 1))
    for wname, title in (("avg", "GEFS ensemble mean"), ("c00", "GEFS control run"),
                         ("obs", "observed temps (perfect forecast)")):
        print("\n" + "=" * 78)
        print("Days 8-15 average, weather = %s" % title)
        print("MAPE %  (bias GW)")
        print("=" * 78)
        print("%-7s" % "ISO" + "".join("%17s" % v for v in VARIANTS))
        for r in results:
            bl = r["weather"].get(wname, {})
            if not bl:
                continue
            cells = []
            for v in VARIANTS:
                cells.append("%6.2f (%+5.2f)" % (_band(bl, v, late, "mape_pct"),
                                                 _band(bl, v, late, "bias_mw") / 1000))
            print("%-7s" % r["iso"].upper() + "".join("%17s" % c for c in cells))

    for r in results:
        bl = r["weather"].get("avg", {})
        print("\n%s by lead, GEFS ensemble mean: MAPE %% (bias GW)" % r["iso"].upper())
        print("%-5s" % "lead" + "".join("%17s" % v for v in ("deployed", "refit", "nolag")))
        for L in range(1, max_lead + 1):
            if L not in bl:
                continue
            print("%-5d" % L + "".join(
                "%17s" % ("%6.2f (%+5.2f)" % (bl[L][v]["mape_pct"], bl[L][v]["bias_mw"] / 1000))
                for v in ("deployed", "refit", "nolag")))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso", action="append", default=None)
    ap.add_argument("--max-lead", type=int, default=15)
    ap.add_argument("--issue-stride", type=int, default=2)
    ap.add_argument("--gefs-workers", type=int, default=6)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out-dir", default="results/forecast_skill/long_lead")
    args = ap.parse_args()

    isos = args.iso or ["all"]
    if "all" in isos:
        isos = list(bt._ALL_ISOS)
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})
    # Same point set as the backtest and the diagnosis, so cached runs are reused.
    gefs_points = sorted({(loc["lat"], loc["lon"])
                          for iso in isos for loc in bt._iso_locations(iso)})

    out_dir = Path(args.out_dir)
    results = []
    for iso in isos:
        results.append(score_iso(iso, args.max_lead, args.refresh, session,
                                 args.issue_stride, gefs_points, args.gefs_workers,
                                 out_dir))
    print_report(results, args.max_lead)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(
        {"issue_stride": args.issue_stride, "switch_lead": SWITCH_LEAD,
         "results": results}, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
