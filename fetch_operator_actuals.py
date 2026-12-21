"""
Fetch actual hourly load from each grid operator's own public data and save
daily means for the refresh and the scoreboard to use when EIA has no data.

Why: since the evening of 2026-12-18, EIA's API has answered every request from
GitHub Actions runners with HTTP 403 and an "Access Denied" page from its web
front end (not the JSON error a bad key gets), so the scheduled refreshes had
no actual loads. This reads the same load from the operators' own files through
the open-source gridstatus library (BSD):

    CAISO  caiso.com Today's Outlook history     ERCOT  ercot.com actual loads
    NYISO  mis.nyiso.com real-time load          ISONE  iso-ne.com five-minute load
    MISO   docs.misoenergy.org daily actual-load report
    SPP    marketplace.spp.org hourly-load files
    PJM    Data Miner 2 (needs a free PJM API key in PJM_API_KEY; skipped without)

gridstatus needs pandas 2.2 and the app pins pandas 3, so the workflows run this
in its own virtualenv. The output is plain JSON that the app reads with the
standard library (src/temperature_modeling/iso_actuals.py):

    {"fetched_at": ..., "source": ..., "actual": {iso: {UTC date: GW}}}

Values are UTC-day means, like the EIA comparison, divided by EIA_RATIO so they
stand in for EIA-930 demand, which the models were trained on.

Usage:
    python fetch_operator_actuals.py --days 40 --out api_cache/operator_actuals.json
    python fetch_operator_actuals.py --calibrate      # operator vs EIA, before the block
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

log = logging.getLogger("operator_actuals")

ISOS = ["pjm", "caiso", "ercot", "miso", "nyiso", "isone", "spp"]

# Operator daily load / EIA-930 daily demand over the same UTC days, measured
# with --calibrate on days before EIA refused the runners.
EIA_RATIO = {
    "caiso": 0.9004,   # Dec 5-17 2026, 13 days, range 0.890-0.912
    "ercot": 1.0001,   # Dec 7-17 2026, 11 days, range 0.999-1.003
    "nyiso": 1.0002,   # Dec 5-17 2026, 13 days, range 0.997-1.004
    "isone": 0.9782,   # Dec 5-17 2026, 13 days, range 0.970-0.989
    "miso":  1.0221,   # Dec 4-17 2026, 14 days, range 1.014-1.034
    "spp":   1.0001,   # Dec 4-17 2026, 14 days, range 0.995-1.011 (SPP area only)
    "pjm":   1.0,      # not measured yet: needs PJM_API_KEY
}

MIN_HOURS = 22        # a UTC day with fewer hours is left out, like a gap
BUDGET_S = 240        # per ISO; ISOs run side by side
KEEP_DAYS = 90        # days the --archive file keeps

SPACE = "JollyAkshay/grid-dashboard"
LAST_GOOD_EIA = "2026-12-18T19:00Z"   # the Space's caches still had EIA actuals before this


def _hourly_mw(df, load_col="Load", time_col=None):
    """UTC-hour mean load (MW) from a gridstatus frame of any interval length."""
    import pandas as pd

    col = time_col or ("Interval Start" if "Interval Start" in df.columns else "Time")
    s = pd.Series(df[load_col].astype(float).values, index=pd.to_datetime(df[col], utc=True))
    s = s[s > 0]
    return s.groupby(s.index.floor("h")).mean()


def _per_day(fetch_day, start, end, deadline):
    """Fetch local days from newest to oldest, so running out of time drops
    the oldest days, which the saved archive already holds, never the recent
    ones the forecast's load lags need."""
    import pandas as pd

    parts, failed, d = [], [], end
    while d >= start:
        if time.monotonic() > deadline:
            log.warning("time budget used up at %s; older days left to the archive", d)
            break
        try:
            s = fetch_day(pd.Timestamp(d))
            if s is not None and len(s):
                parts.append(s)
        except Exception as exc:   # one missing file shouldn't drop the rest
            failed.append(d.isoformat())
            log.debug("%s failed: %s", d, exc)
        d -= timedelta(days=1)
    if failed:
        log.info("%d local day(s) unavailable: %s", len(failed), ", ".join(failed[:6]))
    if not parts:
        return None
    s = pd.concat(parts)
    return s.groupby(level=0).mean()


def hourly_load(iso, start, end, deadline):
    """UTC-hourly operator load in MW for local days start..end, or None."""
    import gridstatus

    if iso == "pjm":
        key = os.environ.get("PJM_API_KEY", "")
        if not key:
            log.info("PJM: no PJM_API_KEY, skipped")
            return None
        g = gridstatus.PJM(api_key=key)
        start = max(start, date.today() - timedelta(days=29))   # inst_load keeps ~30 days
        df = g.get_load(start.isoformat(), end=(end + timedelta(days=1)).isoformat())
        return _hourly_mw(df)
    if iso == "miso":
        g = gridstatus.MISO()
        return _per_day(lambda d: _hourly_mw(g.get_zonal_load_hourly(d), load_col="MISO"),
                        start, end, deadline)
    if iso == "spp":
        g = gridstatus.SPP()

        def day(d):
            df = g.get_hourly_load(d)
            # The file also carries SPP's western balancing area (SWPW), which
            # EIA-930 reports separately; SWPP in EIA is the "SPP" area only.
            df = df[df["Balancing Area Name"].astype(str).str.strip() == "SPP"]
            return _hourly_mw(df.groupby("Interval Start", as_index=False)["Load"].sum())
        return _per_day(day, start, end, deadline)
    g = {"caiso": gridstatus.CAISO, "ercot": gridstatus.Ercot,
         "nyiso": gridstatus.NYISO, "isone": gridstatus.ISONE}[iso]()
    return _per_day(lambda d: _hourly_mw(g.get_load(d)), start, end, deadline)


def daily_gw(iso, start, end, ratio=None, budget_s=BUDGET_S):
    """{UTC date: GW} for whole UTC days start..end. Never raises."""
    t0 = time.monotonic()
    try:
        # local days one either side, so the UTC days at the edges are whole
        hourly = hourly_load(iso, start - timedelta(days=1), end + timedelta(days=1),
                             t0 + budget_s)
    except Exception as exc:
        log.warning("%s: fetch failed: %s", iso.upper(), str(exc)[:200])
        return {}
    if hourly is None or not len(hourly):
        return {}
    ratio = EIA_RATIO.get(iso, 1.0) if ratio is None else ratio
    daily = hourly.groupby(hourly.index.date).agg(["mean", "count"])
    out = {}
    for d, row in daily.iterrows():
        if start <= d <= end and row["count"] >= MIN_HOURS:
            out[d.isoformat()] = round(float(row["mean"]) / ratio / 1000, 2)
    log.info("%s: %d whole days in %.0fs", iso.upper(), len(out), time.monotonic() - t0)
    return out


def merge_archive(fresh, archive_path, end, keep_days=KEEP_DAYS):
    """
    Add days saved by earlier runs to this run's {iso: {date: GW}}. Fresh
    values win; days older than keep_days before `end` are dropped.

    ERCOT's own site keeps only about two weeks of load, and a slow SPP or MISO
    download can run out of time, so without this the level correction (28 days)
    never gets enough history.
    """
    try:
        with open(archive_path, encoding="utf-8") as fh:
            old = json.load(fh).get("actual", {}) or {}
    except FileNotFoundError:
        old = {}
    except Exception as exc:
        log.warning("archive %s unreadable, starting over: %s", archive_path, exc)
        old = {}
    cutoff = (end - timedelta(days=keep_days - 1)).isoformat()
    merged = {}
    for iso in sorted(set(old) | set(fresh)):
        days = {d: v for d, v in (old.get(iso) or {}).items() if v is not None}
        days.update(fresh.get(iso) or {})
        merged[iso] = {d: days[d] for d in sorted(days) if cutoff <= d <= end.isoformat()}
    return merged


def fetch_all(isos, start, end):
    with ThreadPoolExecutor(max_workers=len(isos)) as ex:
        futs = {iso: ex.submit(daily_gw, iso, start, end) for iso in isos}
    return {iso: f.result() for iso, f in futs.items()}


def calibrate(isos):
    """Operator / EIA daily ratio over days the Space's caches still had EIA actuals for."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    cut = pd.Timestamp(LAST_GOOD_EIA)
    rev = next(c for c in HfApi().list_repo_commits(SPACE, repo_type="space")
               if pd.Timestamp(c.created_at) < cut)
    print(f"EIA actuals from Space revision {rev.commit_id[:10]} ({rev.created_at})")
    for iso in isos:
        try:
            p = hf_hub_download(SPACE, f"api_cache/{iso}_forecast_cache.json",
                                repo_type="space", revision=rev.commit_id)
            eia = json.load(open(p)).get("comparison", {}).get("actual", {})
        except Exception as exc:
            print(f"{iso}: no EIA history ({exc})")
            continue
        days = sorted(eia)[:-1]          # the last EIA day may be partial
        if not days:
            print(f"{iso}: no EIA days")
            continue
        op = daily_gw(iso, date.fromisoformat(days[0]), date.fromisoformat(days[-1]), ratio=1.0)
        pairs = [(d, eia[d], op[d]) for d in days if d in op and eia[d]]
        if not pairs:
            print(f"{iso}: no overlapping days")
            continue
        r = [o / e for _, e, o in pairs]
        print(f"{iso}: {len(pairs)} days {pairs[0][0]}..{pairs[-1][0]}  ratio mean={sum(r)/len(r):.4f} "
              f"min={min(r):.4f} max={max(r):.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--days", type=int, default=40, help="days back from yesterday")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--isos", default=",".join(ISOS))
    ap.add_argument("--out", default="api_cache/operator_actuals.json")
    ap.add_argument("--archive", help="JSON saved by earlier runs (same format): merged "
                    "into this run's data, and rewritten with the result")
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("gridstatus", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    isos = [i.strip().lower() for i in args.isos.split(",") if i.strip()]

    if args.calibrate:
        calibrate(isos)
        return 0

    today = datetime.now(timezone.utc).date()
    end = date.fromisoformat(args.end) if args.end else today - timedelta(days=1)
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=args.days - 1)
    actual = fetch_all(isos, start, end)
    fresh_counts = {iso: len(actual.get(iso, {})) for iso in isos}
    if args.archive:
        actual = merge_archive(actual, args.archive, end)
    out = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "grid operators' own published load via gridstatus, scaled to EIA-930",
        "start": start.isoformat(), "end": end.isoformat(),
        "actual": actual,
    }
    for path in [args.out] + ([args.archive] if args.archive else []):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
    for iso in isos:
        days = sorted(actual.get(iso, {}))
        print(f"{iso.upper()}: {len(days)} days ({fresh_counts[iso]} fetched this run)"
              + (f" ({days[0]}..{days[-1]})" if days else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
