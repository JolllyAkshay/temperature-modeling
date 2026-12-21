"""
Capped WeatherNext 3 pull for ERCOT, built for the free BigQuery sandbox.

WeatherNext 3 forecasts sit in BigQuery after Google approves access. The
sandbox gives 1 TiB of queries a month with no billing account, and stops
queries past that, so nothing can charge. This script adds its own budget on
top, so a backfill can't use up the month by accident:

  - reads only the variables asked for, at the 12 ERCOT load locations
    (cells within --radius-m of each), for one forecast run a day
    (--init-hour, default 00 UTC), lead times up to --max-hours
  - filters on init_time (the partition key) and geography (the cluster key),
    as Google's BigQuery guide advises; LIMIT alone doesn't cut the bytes read
  - dry-runs every query first (free) and skips it if the month's total would
    pass --monthly-cap-gib (default 900 GiB, under the 1 TiB free tier)
  - also sets maximum_bytes_billed on each job, so BigQuery itself refuses a
    query that would read more than the budget left
  - keeps the month's running total in <out>/budget.json and writes one CSV
    per forecast run to <out>/<init date>.csv for committing to the repo

Configuration (env or flags; nothing here signs up for anything):
  WEATHERNEXT_PROJECT   your sandbox project id
  WEATHERNEXT_TABLE     full table id from the listing, e.g.
                        <project>.<dataset>.weathernext_3_0_0_0p1deg
  gcloud login, GOOGLE_APPLICATION_CREDENTIALS, or (in GitHub) the
  WeatherNext Pull workflow's Workload Identity Federation sign-in

Usage
    pip install google-cloud-bigquery
    python weathernext_pull.py schema              # free: lists the table's columns
    python weathernext_pull.py pull --start 2026-01-01 --end 2026-01-31 --dry-run
    python weathernext_pull.py pull --start 2026-01-01 --end 2026-01-31
"""

import argparse
import csv
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

_HERE = Path(__file__).parent
GIB = 1024 ** 3
TIB = 1024 ** 4
MIN_BILLED = 10 * 1024 ** 2        # BigQuery bills at least 10 MB per query
DEFAULT_VARIABLES = ["temperature_2m_mean", "wind_speed_10m_mean"]
_SAFE = set("abcdefghijklmnopqrstuvwxyz0123456789_")


def _locations():
    import importlib.util
    path = _HERE / "src" / "temperature_modeling" / "ercot.py"
    spec = importlib.util.spec_from_file_location("_ercot_locations", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ERCOT_LOAD_LOCATIONS


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def check_identifier(name):
    """Variable names go into SQL, so allow only plain column names."""
    if not name or set(name) - _SAFE or name[0].isdigit():
        raise ValueError("not a plain column name: %r" % name)
    return name


def check_table(table):
    parts = table.split(".")
    ok = len(parts) == 3 and all(p and set(p.lower()) <= _SAFE | {"-"} for p in parts)
    if not ok:
        raise ValueError("table must be project.dataset.table, got %r" % table)
    return table


def bbox_wkt(locations, radius_m):
    """A box around all points, padded by the radius, as WKT.

    A plain geography filter in WHERE lets BigQuery skip clustered blocks
    outside Texas before the join runs.
    """
    pad = radius_m / 111000.0 + 0.05
    lats = [float(l["lat"]) for l in locations]
    lons = [float(l["lon"]) for l in locations]
    s, n = min(lats) - pad, max(lats) + pad
    wst, e = min(lons) - pad, max(lons) + pad
    return "POLYGON((%.3f %.3f, %.3f %.3f, %.3f %.3f, %.3f %.3f, %.3f %.3f))" % (
        wst, s, e, s, e, n, wst, n, wst, s)


def build_query(table, variables, locations, radius_m, max_hours):
    """One forecast run at the ERCOT points; init time is a query parameter."""
    check_table(table)
    cols = ",\n  ".join("f.%s" % check_identifier(v) for v in variables)
    points = " UNION ALL\n    ".join(
        "SELECT '%s' AS label, %.4f AS lat, %.4f AS lon" % (
            loc["label"].replace("'", ""), float(loc["lat"]), float(loc["lon"]))
        for loc in locations)
    return (
        "WITH points AS (\n    %s\n)\n"
        "SELECT\n  t.init_time,\n  p.label,\n  ST_Y(t.geography) AS cell_lat,\n"
        "  ST_X(t.geography) AS cell_lon,\n  f.time AS valid_time,\n  f.hours,\n  %s\n"
        "FROM `%s` AS t\n"
        "JOIN points AS p\n"
        "  ON ST_DWITHIN(t.geography, ST_GEOGPOINT(p.lon, p.lat), %d)\n"
        "CROSS JOIN UNNEST(t.forecast) AS f\n"
        "WHERE t.init_time = @init_time\n"
        "  AND ST_INTERSECTS(t.geography, ST_GEOGFROMTEXT('%s'))\n"
        "  AND f.hours <= %d\n"
        "ORDER BY p.label, f.hours"
        % (points, cols, table, int(radius_m), bbox_wkt(locations, radius_m), int(max_hours))
    )


def billed_estimate(bytes_processed):
    """What a query counts against the free tier: at least 10 MB, rounded up to 1 MB."""
    b = max(int(bytes_processed or 0), MIN_BILLED)
    return int(math.ceil(b / 1024 ** 2) * 1024 ** 2)


class Budget:
    """Month-to-date bytes, kept in a small JSON file."""

    def __init__(self, path, cap_bytes, today=None):
        self.path = Path(path)
        self.cap = int(cap_bytes)
        self.month = (today or datetime.now(timezone.utc).date()).strftime("%Y-%m")
        self.used = 0
        self.queries = 0
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("month") == self.month:
                self.used = int(data.get("bytes", 0))
                self.queries = int(data.get("queries", 0))

    @property
    def remaining(self):
        return max(self.cap - self.used, 0)

    def allows(self, estimate):
        return self.used + estimate <= self.cap

    def record(self, billed):
        self.used += int(billed)
        self.queries += 1
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(
            {"month": self.month, "bytes": self.used, "queries": self.queries,
             "cap_bytes": self.cap}, indent=2), encoding="utf-8")


def init_times(start, end, hour):
    d = start
    while d <= end:
        yield datetime(d.year, d.month, d.day, hour, tzinfo=timezone.utc)
        d += timedelta(days=1)


def write_rows(path, rows, variables):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["init_time", "label", "cell_lat", "cell_lon", "valid_time", "hours"] + list(variables)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            out = {}
            for k in fields:
                v = r[k] if k in r else None
                out[k] = v.isoformat() if hasattr(v, "isoformat") else v
            w.writerow(out)


# ---------------------------------------------------------------------------
# BigQuery steps
# ---------------------------------------------------------------------------

def _job_config(bq, init, dry_run, max_bytes=None):
    cfg = bq.QueryJobConfig(
        query_parameters=[bq.ScalarQueryParameter("init_time", "TIMESTAMP", init)],
        dry_run=dry_run,
        use_query_cache=False if dry_run else True,
    )
    if max_bytes is not None:
        cfg.maximum_bytes_billed = int(max_bytes)
    return cfg


def pull(client, bq, table, variables, start, end, out_dir, cap_bytes,
         init_hour=0, radius_m=8000, max_hours=240, dry_run_only=False,
         locations=None, today=None, log=print):
    """Run one capped query per day. Returns a list of per-day outcomes."""
    locations = locations or _locations()
    sql = build_query(table, variables, locations, radius_m, max_hours)
    budget = Budget(Path(out_dir) / "budget.json", cap_bytes, today=today)
    outcomes = []
    for init in init_times(start, end, init_hour):
        tag = init.strftime("%Y-%m-%d")
        target = Path(out_dir) / ("%s.csv" % tag)
        if target.exists():
            outcomes.append({"init": tag, "status": "already_saved"})
            continue
        dry = client.query(sql, job_config=_job_config(bq, init, True))
        est = billed_estimate(dry.total_bytes_processed)
        if not budget.allows(est):
            log("%s: skipped, needs %.2f GiB and %.2f GiB is left this month"
                % (tag, est / GIB, budget.remaining / GIB))
            outcomes.append({"init": tag, "status": "over_budget", "estimate": est})
            break
        if dry_run_only:
            log("%s: would read %.3f GiB" % (tag, est / GIB))
            outcomes.append({"init": tag, "status": "dry_run", "estimate": est})
            continue
        job = client.query(sql, job_config=_job_config(bq, init, False, budget.remaining))
        rows = [dict(r.items()) for r in job.result()]
        billed = job.total_bytes_billed if job.total_bytes_billed is not None else est
        budget.record(billed)
        write_rows(target, rows, variables)
        log("%s: %d rows, %.3f GiB billed, %.1f GiB used this month"
            % (tag, len(rows), billed / GIB, budget.used / GIB))
        outcomes.append({"init": tag, "status": "saved", "rows": len(rows), "billed": billed})
    return outcomes


def _client(project):
    from google.cloud import bigquery as bq
    return bq.Client(project=project), bq


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", default=os.environ.get("WEATHERNEXT_PROJECT"))
    ap.add_argument("--table", default=os.environ.get("WEATHERNEXT_TABLE"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("schema")
    p = sub.add_parser("pull")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--variables", default=",".join(DEFAULT_VARIABLES))
    p.add_argument("--init-hour", type=int, default=0, choices=[0, 6, 12, 18])
    p.add_argument("--max-hours", type=int, default=240)
    p.add_argument("--radius-m", type=int, default=8000)
    p.add_argument("--monthly-cap-gib", type=float, default=900.0)
    p.add_argument("--out", default=str(_HERE / "weathernext" / "ercot"))
    p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not args.project or not args.table:
        raise SystemExit("Set WEATHERNEXT_PROJECT and WEATHERNEXT_TABLE (or --project, --table)")
    check_table(args.table)
    client, bq = _client(args.project)

    if args.cmd == "schema":
        table = client.get_table(args.table)      # metadata call, reads no data
        print("%s: %s rows, %.1f GiB" % (args.table, table.num_rows, (table.num_bytes or 0) / GIB))
        for field in table.schema:
            print("  %s %s" % (field.name, field.field_type))
            for sub_field in getattr(field, "fields", ()) or ():
                print("    %s %s" % (sub_field.name, sub_field.field_type))
        return

    cap = int(args.monthly_cap_gib * GIB)
    if cap >= TIB:
        raise SystemExit("--monthly-cap-gib must stay under 1024 (the free tier)")
    variables = [check_identifier(v.strip()) for v in args.variables.split(",") if v.strip()]
    return pull(client, bq, args.table, variables,
                date.fromisoformat(args.start), date.fromisoformat(args.end),
                args.out, cap, init_hour=args.init_hour, radius_m=args.radius_m,
                max_hours=args.max_hours, dry_run_only=args.dry_run)


if __name__ == "__main__":
    main()
