"""
How far off is the live forecast on holidays without the `holidays` package?

For each grid: does the saved model use the holiday flags at all, and on
recent holidays, what would the model have said with the flags off (as live
today) and on, against actual load. Read-only: prints a table, writes nothing.
"""
import os
import sys
from datetime import date, timedelta

import requests

sys.path.insert(0, "src")
import precache_forecasts as pf
from temperature_modeling import pjm_load
from temperature_modeling.agent import drivers
from temperature_modeling.iso_actuals import load_operator_actuals

import holidays as hol

FLAGS = {16: "holiday", 21: "holiday week", 22: "bridge day"}
archive = os.environ.get("OPERATOR_ACTUALS_PATH", "api_cache/operator_actuals_archive.json")
today = date.today()
end = today - timedelta(days=2)
days = [end - timedelta(days=k) for k in range(49, -1, -1)]
us = hol.US()
special = [d for d in days if d in us or (d - timedelta(days=1)) in us or (d + timedelta(days=1)) in us]


def booster_of(model):
    for v in vars(model).values():
        if hasattr(v, "get_booster"):
            return v.get_booster()
        if hasattr(v, "get_score"):
            return v
    return None


def name_of(d):
    if d in us:
        return us.get(d)
    return "next to " + (us.get(d - timedelta(days=1)) or us.get(d + timedelta(days=1)) or "")


for iso in os.environ.get("ISOS", "caiso,ercot,miso,nyiso,isone,spp").split(","):
    try:
        cfg = pf._ISOS[iso]
        model = pf.load_load_model(cfg["model_path"])
        b = booster_of(model)
        if b is not None:
            score = b.get_score(importance_type="weight")
            used = {FLAGS[i]: int(score.get(f"f{i}", 0)) for i in FLAGS}
            print(f"\n{iso.upper()} model splits on: {used}  (of {int(sum(score.values()))} splits)", flush=True)
        else:
            print(f"\n{iso.upper()}: booster not found; attrs {list(vars(model))}", flush=True)
        actual = load_operator_actuals(iso, archive)
        s = requests.Session()
        past = {}
        for loc in cfg["locations"]:
            r = pf._fetch_one(loc["label"], loc["lat"], loc["lon"], s, forecast_days=1, past_days=60)
            if r and r.get("past"):
                past[loc["label"]] = pf._past_weather(r["past"])
        runs = {}
        for label, lib in (("off", None), ("on", us)):
            pjm_load._US_HOLIDAYS = lib
            runs[label] = {r["date"]: r for r in drivers.observed_days(
                model, past, actual, cfg["locations"], cfg["weighted_avg_fn"], days)}
        pjm_load._US_HOLIDAYS = None
        ordinary = [abs(r["predicted_mw"] - r["actual_mw"]) / r["actual_mw"] for d, r in runs["off"].items()
                    if date.fromisoformat(d) not in special]
        if ordinary:
            print(f"  ordinary days: mean miss {100 * sum(ordinary) / len(ordinary):.1f}% over {len(ordinary)} days")
        for d in special:
            k = d.isoformat()
            off, on = runs["off"].get(k), runs["on"].get(k)
            if not off:
                continue
            a = off["actual_mw"]
            print(f"  {k} {name_of(d)}: actual {a / 1000:.1f} GW, "
                  f"flags off {off['predicted_mw'] / 1000:.1f} ({100 * (off['predicted_mw'] - a) / a:+.1f}%), "
                  f"flags on {on['predicted_mw'] / 1000:.1f} ({100 * (on['predicted_mw'] - a) / a:+.1f}%)", flush=True)
    except Exception as e:
        print(f"{iso}: failed: {e!r}", flush=True)
