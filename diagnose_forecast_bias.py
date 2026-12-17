"""
Why does the load forecast run low at long leads?

Replays the same issue dates as backtest_forecast_skill.py --source gefs and,
for every (issue date, lead), scores five versions of the forecast that differ
in one input at a time:

  era5         observed temps, observed load lags (no forecast at all)
  anal_rec     observed temps for the whole horizon, load lags from the
               model's own earlier predictions (production's recursion)
  gefs_rec     GEFS temps, recursive load lags  -- the backtest as reported
  gefs_oracle  GEFS temps, observed load lags   -- what perfect lags would buy
  gefs_snaive  GEFS temps, load lags from the same weekday of the last
               observed week (a lag scheme production could actually use)

With --members c00,p01,... it also scores, with recursive lags:

  ctl_rec      the GEFS control run (one unsmoothed run, like the single
               deterministic GFS run production uses)
  ens_rec      the load forecast averaged over those members, instead of
               one load forecast from the ensemble-mean temperature

So for each lead:
  anal_rec  - era5        = cost of the recursion with perfect weather
  gefs_rec  - anal_rec    = cost of the weather forecast, recursion kept
  gefs_rec  - gefs_oracle = cost of the recursion, forecast weather kept

It also reports the GEFS temperature error by lead (mean error and how far
the forecast anomaly shrinks toward normal), bias on cold, mild and hot days,
and how the test-window load compares with the load the model trained on.

    python diagnose_forecast_bias.py --iso all --issue-stride 2 \
        --out-dir results/forecast_skill/diagnosis
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from datetime import timedelta
from pathlib import Path

import requests

import backtest_forecast_skill as bt

BASE_VARIANTS = ["era5", "anal_rec", "gefs_rec", "gefs_oracle", "gefs_snaive"]


def _variants(rows):
    extra = [v for v in ("ctl_rec", "ens_rec") if rows and v in rows[0]]
    return BASE_VARIANTS + extra


def _wavg_day(ctx, temps_by_label, idx):
    vals = {lbl: v[idx] for lbl, v in temps_by_label.items()}
    return ctx["wavg"](vals) if vals else None


def _one_day(ctx, target, day_temps, temp_hist_f, load_hist):
    """Single-day prediction with explicit lag history (7 values each)."""
    labels = [loc["label"] for loc in ctx["locations"]]
    kwargs = dict(
        forecast_temps_c={l: [day_temps[l][0]] for l in labels},
        forecast_hi_c={l: [day_temps[l][1]] for l in labels},
        forecast_lo_c={l: [day_temps[l][2]] for l in labels},
        gefs_spread_c={}, forecast_dates=[target],
        recent_avg_temps_f=temp_hist_f,
        locations=ctx["locations"], weighted_avg_fn=ctx["wavg"],
        recent_actual_loads_mw=load_hist,
    )
    fcs = ctx["model"].predict_with_uncertainty(**kwargs)
    return fcs[0].mean_load_mw if fcs else None


def diagnose_iso(iso, max_lead, refresh, session, issue_stride, gefs_points, workers,
                 members=()):
    ctx = bt.load_inputs(iso, max_lead, refresh, session, source="gefs",
                         issue_stride=issue_stride, gefs_points=gefs_points,
                         gefs_workers=workers)
    wx, actual, locs = ctx["wx"], ctx["actual"], ctx["locations"]
    labels = [loc["label"] for loc in locs]
    blend = ctx["blend_analysis"]
    an = {l: wx[l]["analysis"] for l in labels}

    # 1. Recursive replays: GEFS temps (as reported) and observed temps.
    rec_gefs, rec_anal = [], []
    bt._replay(ctx["issue_dates"], wx, locs, ctx["wavg"], ctx["model"], actual,
               max_lead, True, blend, records=rec_gefs)
    wx_anal = {}
    for l in labels:
        wx_anal[l] = {lead: an[l] for lead in range(1, max_lead + 1)}
        wx_anal[l]["analysis"] = an[l]
    bt._replay(ctx["issue_dates"], wx_anal, locs, ctx["wavg"], ctx["model"], actual,
               max_lead, True, blend, records=rec_anal)
    g = {(t, L): p for t, L, p in rec_gefs}
    a = {(t, L): p for t, L, p in rec_anal}

    # 2. Individual members, each replayed with its own recursion.
    mem_pred, mem_wx = {}, {}
    for m in members:
        print("  Fetching GEFS member %s ..." % m, flush=True)
        runs = bt._gefs_fetch_runs(ctx["issue_dates"], gefs_points, max_lead,
                                   refresh, workers, m)
        wx_m = {}
        for loc in locs:
            l, pt = loc["label"], (loc["lat"], loc["lon"])
            wx_m[l] = {"analysis": an[l]}
            for lead in range(1, max_lead + 1):
                wx_m[l][lead] = {init + timedelta(days=lead): run[pt][lead]
                                 for init, run in runs.items() if lead in run.get(pt, {})}
        rec = []
        bt._replay(ctx["issue_dates"], wx_m, locs, ctx["wavg"], ctx["model"], actual,
                   max_lead, True, blend, records=rec)
        mem_pred[m] = {(t, L): p for t, L, p in rec}
        mem_wx[m] = wx_m

    rows = []
    for (t, L), p_gefs in sorted(g.items()):
        target = t + timedelta(days=L)
        if target not in actual or (t, L) not in a:
            continue
        # GEFS temps for every horizon day up to the target, from issue t.
        fc = {}
        ok = True
        for i in range(1, L + 1):
            d = t + timedelta(days=i)
            day = {}
            for l in labels:
                v = wx[l].get(i, {}).get(d)
                if v is None:
                    ok = False
                    break
                day[l] = v
            if not ok:
                break
            fc[d] = day
        an_day = {l: an[l].get(target) for l in labels}
        if not ok or any(v is None for v in an_day.values()):
            continue
        if any((t, L) not in mem_pred[m] for m in members):
            continue

        days_back = [target - timedelta(days=k) for k in range(7, 0, -1)]
        # Temp lag history as production sees it: observed up to t, forecast after.
        th_fc = [blend(d) if d <= t else _wavg_day(ctx, fc[d], 0) for d in days_back]
        th_an = [blend(d) for d in days_back]
        lh_obs = [actual.get(d) for d in days_back]

        def snaive(d):
            if d <= t:
                return actual.get(d)
            back = 7 * math.ceil((d - t).days / 7)
            return actual.get(d - timedelta(days=back))
        lh_sn = [snaive(d) for d in days_back]
        if any(v is None for v in th_fc + th_an + lh_obs + lh_sn):
            continue

        try:
            p_era5 = _one_day(ctx, target, an_day, th_an, lh_obs)
            p_orac = _one_day(ctx, target, fc[target], th_fc, lh_obs)
            p_sn = _one_day(ctx, target, fc[target], th_fc, lh_sn)
        except Exception as exc:  # keep going; count is in the output
            print("    %s %s L%d: %s" % (iso, t, L, exc))
            continue

        row = {
            "iso": iso, "issue": t.isoformat(), "lead": L,
            "target": target.isoformat(), "actual": actual[target],
            "era5": p_era5, "anal_rec": a[(t, L)], "gefs_rec": p_gefs,
            "gefs_oracle": p_orac, "gefs_snaive": p_sn,
            "fc_avg_f": _wavg_day(ctx, fc[target], 0), "an_avg_f": blend(target, 0),
            "fc_hi_f": _wavg_day(ctx, fc[target], 1), "an_hi_f": blend(target, 1),
            "fc_lo_f": _wavg_day(ctx, fc[target], 2), "an_lo_f": blend(target, 2),
        }
        if members:
            row["ens_rec"] = statistics.mean(mem_pred[m][(t, L)] for m in members)
            if "c00" in members:
                row["ctl_rec"] = mem_pred["c00"][(t, L)]
                row["ctl_avg_f"] = _wavg_day(
                    ctx, {l: mem_wx["c00"][l][L][target] for l in labels}, 0)
        rows.append(row)

    train_loads = [actual[d] for d in ctx["train_dates"]]
    test_loads = [actual[d] for d in ctx["test_dates"]]
    yoy = [(actual[d], actual.get(d - timedelta(days=364))) for d in ctx["test_dates"]]
    yoy = [(x, y) for x, y in yoy if y]
    level = {
        "train_max_mw": max(train_loads), "test_max_mw": max(test_loads),
        "test_days_above_train_max": sum(v > max(train_loads) for v in test_loads),
        "n_test_days": len(test_loads),
        "yoy_change_pct": (100 * (sum(x for x, _ in yoy) / sum(y for _, y in yoy) - 1)
                           if yoy else None),
        "n_yoy_days": len(yoy),
    }
    return rows, level


def _slope(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")


def summarize(iso, rows, level, max_lead):
    VARIANTS = _variants(rows)
    out = {"iso": iso, "level": level, "variants": VARIANTS,
           "by_lead": {}, "by_temp_l15": {}, "by_month_l15": {}}
    if not rows:
        return out
    mean_load = statistics.mean(r["actual"] for r in rows)
    out["mean_load_mw"] = mean_load
    # Normal temp per target date: 31-day centered mean of observed temps.
    an_by_day = {}
    for r in rows:
        an_by_day[r["target"]] = r["an_avg_f"]
    days = sorted(an_by_day)
    from datetime import date as _d
    dd = {_d.fromisoformat(k): v for k, v in an_by_day.items()}
    normal = {}
    for k in days:
        x = _d.fromisoformat(k)
        win = [dd[x + timedelta(days=j)] for j in range(-15, 16) if x + timedelta(days=j) in dd]
        normal[k] = statistics.mean(win)

    for L in range(1, max_lead + 1):
        rs = [r for r in rows if r["lead"] == L]
        if not rs:
            continue
        e = {}
        for v in VARIANTS:
            e[v + "_bias_mw"] = statistics.mean(r[v] - r["actual"] for r in rs)
            e[v + "_mape"] = statistics.mean(abs(r[v] - r["actual"]) / r["actual"] * 100
                                             for r in rs)
        e["n"] = len(rs)
        e["temp_err_avg_f"] = statistics.mean(r["fc_avg_f"] - r["an_avg_f"] for r in rs)
        e["temp_err_hi_f"] = statistics.mean(r["fc_hi_f"] - r["an_hi_f"] for r in rs)
        e["temp_err_lo_f"] = statistics.mean(r["fc_lo_f"] - r["an_lo_f"] for r in rs)
        e["temp_mae_avg_f"] = statistics.mean(abs(r["fc_avg_f"] - r["an_avg_f"]) for r in rs)
        an_anom = [r["an_avg_f"] - normal[r["target"]] for r in rs]
        fc_anom = [r["fc_avg_f"] - normal[r["target"]] for r in rs]
        e["anomaly_slope"] = _slope(an_anom, fc_anom)   # 1 = keeps the swings
        e["anomaly_sd_ratio"] = (statistics.pstdev(fc_anom) / statistics.pstdev(an_anom)
                                 if statistics.pstdev(an_anom) else float("nan"))
        if "ctl_avg_f" in rs[0]:
            ctl_anom = [r["ctl_avg_f"] - normal[r["target"]] for r in rs]
            e["ctl_temp_err_avg_f"] = statistics.mean(r["ctl_avg_f"] - r["an_avg_f"]
                                                      for r in rs)
            e["ctl_anomaly_sd_ratio"] = (statistics.pstdev(ctl_anom)
                                         / statistics.pstdev(an_anom)
                                         if statistics.pstdev(an_anom) else float("nan"))
        out["by_lead"][str(L)] = e

    rs = [r for r in rows if r["lead"] == max_lead]
    if len(rs) >= 9:
        anoms = sorted(r["an_avg_f"] - normal[r["target"]] for r in rs)
        lo, hi = anoms[len(anoms) // 3], anoms[2 * len(anoms) // 3]
        groups = {"colder than normal": [], "near normal": [], "warmer than normal": []}
        for r in rs:
            x = r["an_avg_f"] - normal[r["target"]]
            k = ("colder than normal" if x < lo else
                 "warmer than normal" if x >= hi else "near normal")
            groups[k].append(r)
        for k, g in groups.items():
            if g:
                out["by_temp_l15"][k] = {
                    "n": len(g),
                    "temp_err_avg_f": statistics.mean(r["fc_avg_f"] - r["an_avg_f"] for r in g),
                    **{v + "_bias_mw": statistics.mean(r[v] - r["actual"] for r in g)
                       for v in VARIANTS},
                }
        months = sorted({r["target"][:7] for r in rs})
        for m in months:
            g = [r for r in rs if r["target"][:7] == m]
            out["by_month_l15"][m] = {
                "n": len(g),
                "temp_err_avg_f": statistics.mean(r["fc_avg_f"] - r["an_avg_f"] for r in g),
                **{v + "_bias_mw": statistics.mean(r[v] - r["actual"] for r in g)
                   for v in VARIANTS},
            }
    return out


def print_report(s, max_lead):
    VARIANTS = s["variants"]
    iso = s["iso"].upper()
    lv = s["level"]
    print("\n" + "=" * 78)
    print("%s  mean load %.0f MW" % (iso, s.get("mean_load_mw", float("nan"))))
    print("  training max %.0f MW, test max %.0f MW, %d of %d test days above training max"
          % (lv["train_max_mw"], lv["test_max_mw"], lv["test_days_above_train_max"],
             lv["n_test_days"]))
    if lv["yoy_change_pct"] is not None:
        print("  test-window load vs the same days a year earlier: %+.1f%% (%d days)"
              % (lv["yoy_change_pct"], lv["n_yoy_days"]))
    print("\n  Bias MW by lead (forecast minus actual)")
    print("  %4s %4s " % ("Lead", "N") + "".join("%12s" % v for v in VARIANTS)
          + "   %8s %8s %7s" % ("dT avg F", "|dT| F", "anomSD"))
    for L in range(1, max_lead + 1):
        e = s["by_lead"].get(str(L))
        if not e:
            continue
        print("  %4d %4d " % (L, e["n"])
              + "".join("%12.0f" % e[v + "_bias_mw"] for v in VARIANTS)
              + "   %+8.2f %8.2f %7.2f" % (e["temp_err_avg_f"], e["temp_mae_avg_f"],
                                           e["anomaly_sd_ratio"]))
    if any("ctl_anomaly_sd_ratio" in e for e in s["by_lead"].values()):
        print("\n  GEFS control run temps: mean error and swing ratio by lead")
        for L in range(1, max_lead + 1):
            e = s["by_lead"].get(str(L))
            if e and "ctl_anomaly_sd_ratio" in e:
                print("  %4d  dT %+6.2f F  anomSD %5.2f   (ensemble mean: %+6.2f F, %5.2f)"
                      % (L, e["ctl_temp_err_avg_f"], e["ctl_anomaly_sd_ratio"],
                         e["temp_err_avg_f"], e["anomaly_sd_ratio"]))
    print("\n  MAPE % by lead")
    print("  %4s " % "Lead" + "".join("%12s" % v for v in VARIANTS))
    for L in range(1, max_lead + 1):
        e = s["by_lead"].get(str(L))
        if e:
            print("  %4d " % L + "".join("%12.2f" % e[v + "_mape"] for v in VARIANTS))
    if s["by_temp_l15"]:
        print("\n  Lead %d bias MW by observed temp anomaly" % max_lead)
        for k, e in s["by_temp_l15"].items():
            print("  %-20s n=%3d  dT %+5.2f F  " % (k, e["n"], e["temp_err_avg_f"])
                  + "  ".join("%s %6.0f" % (v, e[v + "_bias_mw"]) for v in VARIANTS))
    if s["by_month_l15"]:
        print("\n  Lead %d bias MW by month" % max_lead)
        for k, e in s["by_month_l15"].items():
            print("  %s n=%3d  dT %+5.2f F  " % (k, e["n"], e["temp_err_avg_f"])
                  + "  ".join("%s %6.0f" % (v, e[v + "_bias_mw"]) for v in VARIANTS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso", action="append", default=None)
    ap.add_argument("--max-lead", type=int, default=15)
    ap.add_argument("--issue-stride", type=int, default=2)
    ap.add_argument("--gefs-workers", type=int, default=6)
    ap.add_argument("--members", default="",
                    help="comma-separated GEFS members to also score, e.g. "
                         "c00,p01,p02,p03,p04 (control first)")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out-dir", default="results/forecast_skill/diagnosis")
    args = ap.parse_args()

    isos = args.iso or ["pjm"]
    if "all" in isos:
        isos = list(bt._ALL_ISOS)
    session = requests.Session()
    session.headers.update({"User-Agent": "temperature-modeling/1.0"})
    gefs_points = sorted({(loc["lat"], loc["lon"])
                          for iso in isos for loc in bt._iso_locations(iso)})

    members = [m.strip() for m in args.members.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries, all_rows = [], []
    for iso in isos:
        rows, level = diagnose_iso(iso, args.max_lead, args.refresh, session,
                                   args.issue_stride, gefs_points, args.gefs_workers,
                                   members)
        s = summarize(iso, rows, level, args.max_lead)
        print_report(s, args.max_lead)
        summaries.append(s)
        all_rows += rows

    if all_rows:
        # Plain CSV: the repo's .gitattributes sends *.gz to Git LFS.
        with open(out_dir / "rows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows({k: round(v, 2) if isinstance(v, float) else v
                         for k, v in r.items()} for r in all_rows)
    (out_dir / "summary.json").write_text(json.dumps(
        {"issue_stride": args.issue_stride, "members": members, "isos": summaries},
        indent=2))
    print("\nWrote %s" % out_dir)


if __name__ == "__main__":
    main()
