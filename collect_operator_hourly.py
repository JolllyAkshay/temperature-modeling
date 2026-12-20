"""
Hourly load history from each grid operator's own published data, for the
hourly backtest while EIA refuses GitHub runners (since 2026-12-18).

Uses fetch_operator_actuals.hourly_load (gridstatus, BSD), so it runs in the
same pandas-2.2 virtualenv as that script. Writes one CSV per grid and month,

    api_cache/operator_hourly/<iso>_<YYYY-MM>.csv   (utc_hour, load_mw)

with utc_hour in EIA-930's form: "YYYY-MM-DDTHH", the UTC hour the hour ends.
Finished months are kept, so a rerun resumes where the last one stopped.

PJM is left out: gridstatus reads PJM's instantaneous load, which keeps only
about 30 days.

Usage (in the gridstatus virtualenv):
    python collect_operator_hourly.py --start 2023-11-01 --end 2026-12-18 \
        --isos caiso,miso,nyiso,isone,spp
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).parent / "api_cache" / "operator_hourly"
log = logging.getLogger("operator_hourly")


def months(start, end):
    cur = date(start.year, start.month, 1)
    while cur <= end:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        yield max(cur, start), min(end, nxt - timedelta(days=1)), cur.strftime("%Y-%m")
        cur = nxt


def to_rows(hourly):
    """UTC hour-start Series (MW) -> rows keyed by EIA-style hour ending."""
    import pandas as pd
    s = hourly.dropna()
    ends = (s.index + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H")
    return pd.DataFrame({"utc_hour": ends, "load_mw": s.round(1).to_numpy()})


def collect(iso, start, end, budget_s, today):
    from fetch_operator_actuals import hourly_load
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    done = skipped = 0
    for a, b, tag in months(start, end):
        path = OUT / ("%s_%s.csv" % (iso, tag))
        month_over = b < today - timedelta(days=2)
        if path.exists() and month_over:
            skipped += 1
            continue
        if time.monotonic() - t0 > budget_s:
            log.warning("%s: time budget used up at %s", iso.upper(), tag)
            break
        try:
            s = hourly_load(iso, a, b, t0 + budget_s)
        except Exception as exc:
            log.warning("%s %s failed: %s", iso.upper(), tag, str(exc)[:160])
            continue
        if s is None or not len(s):
            log.info("%s %s: no data", iso.upper(), tag)
            continue
        to_rows(s).to_csv(path, index=False)
        done += 1
        log.info("%s %s: %d hours", iso.upper(), tag, len(s))
    log.info("%s: %d months fetched, %d already saved, %.0f s", iso.upper(), done, skipped,
             time.monotonic() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--isos", default="caiso,miso,nyiso,isone,spp")
    ap.add_argument("--budget-min", type=float, default=100.0, help="per grid; grids run side by side")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("gridstatus", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    isos = [i.strip() for i in args.isos.split(",") if i.strip() and i.strip() != "pjm"]
    with ThreadPoolExecutor(max_workers=len(isos)) as ex:
        for f in [ex.submit(collect, iso, start, end, args.budget_min * 60, date.today())
                  for iso in isos]:
            f.result()


if __name__ == "__main__":
    main()
