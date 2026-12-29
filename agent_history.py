"""
Builds and keeps the grid agent's history folder (see
src/temperature_modeling/agent/store.py for the layout).

    python agent_history.py observed --days 90 --out agent_data
        For each grid, the last N finished days: actual load, the model's
        prediction from that day's observed weather and actual recent load,
        and what pushed it up or down. Upserts by date, so the daily job can
        run with --days 5 and a backfill with --days 90. Needs the model
        files in api_cache/ and the operators' load archive
        (OPERATOR_ACTUALS_PATH, default api_cache/operator_actuals_archive.json).
        Weather: Open-Meteo's analysed past days, the same source the live
        level correction uses (at most 92 days back).

    python agent_history.py runs --caches api_cache --out agent_data
        Appends each api_cache/agent/<iso>_run.json written by
        precache_forecasts.py to runs/<iso>.jsonl, keeping the newest 120.

    python agent_history.py scoreboard --src scoreboard/scoreboard.csv --out agent_data
        Copies the daily scoreboard in.

Nothing here uploads anything; the workflows decide where the folder goes.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

log = logging.getLogger("agent_history")
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "src"))

MAX_RUNS = 120


def _read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def upsert_by(path: Path, new_rows: list, key: str, keep: int = 0) -> int:
    rows = {r[key]: r for r in _read_jsonl(path) if key in r}
    for r in new_rows:
        rows[r[key]] = r
    out = [rows[k] for k in sorted(rows)]
    if keep:
        out = out[-keep:]
    _write_jsonl(path, out)
    return len(out)


def cmd_observed(args) -> int:
    import requests
    import precache_forecasts as pf
    from temperature_modeling.agent import drivers
    from temperature_modeling.iso_actuals import load_operator_actuals

    archive = os.environ.get("OPERATOR_ACTUALS_PATH") or str(_HERE / "api_cache" / "operator_actuals_archive.json")
    today = date.today()
    end = today - timedelta(days=2)           # the last day with full actuals
    days = [end - timedelta(days=k) for k in range(args.days - 1, -1, -1)]
    past_days = min(92, args.days + 10)
    out_dir = Path(args.out)
    failures = 0
    for iso in args.isos.split(","):
        cfg = pf._ISOS[iso]
        model = pf.load_load_model(cfg["model_path"])
        if model is None:
            log.error("%s: no model file at %s", iso, cfg["model_path"])
            failures += 1
            continue
        actual = load_operator_actuals(iso, archive)
        if not actual:
            log.warning("%s: no actual load in %s; skipped", iso, archive)
            continue
        session = requests.Session()
        session.headers["User-Agent"] = "agent-history/1.0"
        past_weather = {}
        for loc in cfg["locations"]:
            res = pf._fetch_one(loc["label"], loc["lat"], loc["lon"], session,
                                forecast_days=1, past_days=past_days)
            if res and res.get("past"):
                past_weather[loc["label"]] = pf._past_weather(res["past"])
        if not past_weather:
            log.error("%s: no past weather fetched", iso)
            failures += 1
            continue
        recs = drivers.observed_days(model, past_weather, actual, cfg["locations"],
                                     cfg["weighted_avg_fn"], days)
        n = upsert_by(out_dir / "observed" / f"{iso}.jsonl", recs, "date")
        print(f"{iso.upper()}: {len(recs)} observed days this run, {n} saved "
              f"({len(past_weather)}/{len(cfg['locations'])} weather locations)", flush=True)
    return 1 if failures == len(args.isos.split(",")) else 0


def cmd_runs(args) -> int:
    src = Path(args.caches) / "agent"
    found = 0
    for f in sorted(src.glob("*_run.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("%s unreadable: %s", f, exc)
            continue
        iso = rec.get("iso") or f.name.split("_")[0]
        n = upsert_by(Path(args.out) / "runs" / f"{iso}.jsonl", [rec], "issued_at", keep=MAX_RUNS)
        print(f"{iso.upper()}: run {rec.get('issued_at')} saved ({n} kept)", flush=True)
        found += 1
    if not found:
        print(f"no run records in {src}", flush=True)
    return 0


def cmd_scoreboard(args) -> int:
    src = Path(args.src)
    if not src.exists():
        print(f"no scoreboard at {src}", flush=True)
        return 0
    Path(args.out).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, Path(args.out) / "scoreboard.csv")
    print(f"scoreboard copied ({sum(1 for _ in src.open()) - 1} rows)", flush=True)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("observed")
    o.add_argument("--days", type=int, default=5)
    o.add_argument("--out", default="agent_data")
    o.add_argument("--isos", default="pjm,caiso,ercot,miso,nyiso,isone,spp")
    r = sub.add_parser("runs")
    r.add_argument("--caches", default="api_cache")
    r.add_argument("--out", default="agent_data")
    s = sub.add_parser("scoreboard")
    s.add_argument("--src", default="scoreboard/scoreboard.csv")
    s.add_argument("--out", default="agent_data")
    args = ap.parse_args(argv)
    return {"observed": cmd_observed, "runs": cmd_runs, "scoreboard": cmd_scoreboard}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
