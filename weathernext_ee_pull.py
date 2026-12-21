"""
WeatherNext 3 forecasts for the 12 ERCOT load locations, from Earth Engine.

The BigQuery copy of WeatherNext 3 reads hundreds of GiB per forecast run
even for a handful of points. Earth Engine serves the same 0.1 degree
forecasts as images, and sampling 12 points from them moves a few hundred KB,
free for non-commercial use once the Google Cloud project is registered.

Collection  projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p1deg
            one image per forecast hour; start_time is the run's init time,
            forecast_hour the lead. Full runs at 00, 06, 12, 18 UTC (360 h),
            shorter interim runs in between. Data from 2024-01-01.

What a pull does, for each day in --start..--end:
  - takes the run initialised at --init-hour UTC that day
  - samples --bands at each location for forecast hours 1..--max-hours
  - writes <out>/<YYYY-MM-DD>T<HH>.csv (skipped if it's already there)
A run that isn't in Earth Engine yet is reported and skipped, so a daily
schedule can retry it the next day.

Auth: Application Default Credentials (in GitHub, the WeatherNext workflow's
Workload Identity Federation sign-in) and an Earth Engine-registered project
given by --project or WEATHERNEXT_PROJECT.

Usage
    pip install earthengine-api
    python weathernext_ee_pull.py --start 2026-12-15 --end 2026-12-15
"""

import argparse
import csv
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

_HERE = Path(__file__).parent
COLLECTION = "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p1deg"
FIRST_DAY = date(2024, 1, 1)
SCALE_M = 11132
DEFAULT_BANDS = ["temperature_2m_mean", "wind_speed_10m_mean"]
SCOPES = ["https://www.googleapis.com/auth/earthengine",
          "https://www.googleapis.com/auth/cloud-platform"]
FIELDS_HEAD = ["init_time", "label", "lat", "lon", "forecast_hour", "valid_time"]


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

def init_times(start, end, hour):
    """One UTC init time per day from start to end inclusive."""
    if not 0 <= hour <= 23:
        raise ValueError("init hour must be 0-23")
    start = max(start, FIRST_DAY)
    out, d = [], start
    while d <= end:
        out.append(datetime(d.year, d.month, d.day, hour, tzinfo=timezone.utc))
        d += timedelta(days=1)
    return out


def out_path(out_dir, init):
    return Path(out_dir) / ("%sT%02d.csv" % (init.date().isoformat(), init.hour))


def rows_from_features(info, init, bands):
    """getInfo() of the sampled FeatureCollection -> CSV rows, sorted."""
    rows = []
    for feat in info.get("features", []):
        p = feat.get("properties", {})
        if p.get("forecast_hour") is None or p.get("label") is None:
            continue
        hour = int(p["forecast_hour"])
        row = {
            "init_time": init.strftime("%Y-%m-%dT%H:%MZ"),
            "label": p["label"],
            "lat": p.get("lat"),
            "lon": p.get("lon"),
            "forecast_hour": hour,
            "valid_time": (init + timedelta(hours=hour)).strftime("%Y-%m-%dT%H:%MZ"),
        }
        for b in bands:
            row[b] = p.get(b)
        rows.append(row)
    rows.sort(key=lambda r: (r["label"], r["forecast_hour"]))
    return rows


def write_rows(path, rows, bands):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS_HEAD + list(bands))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Earth Engine
# ---------------------------------------------------------------------------

def sample_run(ee, init, bands, locations, max_hours):
    """Sample one forecast run at every location. Returns getInfo() output."""
    t0 = ee.Date(init.strftime("%Y-%m-%dT%H:%M:%S"))
    images = (ee.ImageCollection(COLLECTION)
              .filterDate(t0, t0.advance(1, "minute"))
              .filter(ee.Filter.lte("forecast_hour", int(max_hours)))
              .select(list(bands)))
    points = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(l["lon"]), float(l["lat"])]),
                   {"label": l["label"], "lat": float(l["lat"]), "lon": float(l["lon"])})
        for l in locations])

    def per_image(img):
        hour = img.get("forecast_hour")
        return img.reduceRegions(collection=points, reducer=ee.Reducer.first(),
                                 scale=SCALE_M).map(lambda f: f.set("forecast_hour", hour))

    return images.map(per_image).flatten().getInfo()


def pull(ee, inits, bands, locations, max_hours, out_dir, log=print):
    results = []
    for init in inits:
        path = out_path(out_dir, init)
        if path.exists():
            results.append((init, "exists", 0))
            continue
        rows = rows_from_features(sample_run(ee, init, bands, locations, max_hours), init, bands)
        if not rows:
            log("%s: not in Earth Engine yet, skipped" % init.strftime("%Y-%m-%dT%HZ"))
            results.append((init, "missing", 0))
            continue
        write_rows(path, rows, bands)
        log("%s: %d rows -> %s" % (init.strftime("%Y-%m-%dT%HZ"), len(rows), path.name))
        results.append((init, "written", len(rows)))
    return results


def init_ee(project):
    import ee
    import google.auth
    creds, _ = google.auth.default(scopes=SCOPES)
    ee.Initialize(credentials=creds, project=project)
    return ee


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", default=os.environ.get("WEATHERNEXT_PROJECT"))
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--init-hour", type=int, default=0)
    ap.add_argument("--max-hours", type=int, default=240)
    ap.add_argument("--bands", default=",".join(DEFAULT_BANDS))
    ap.add_argument("--out", default=str(_HERE / "weathernext" / "ercot_ee"))
    args = ap.parse_args(argv)
    if not args.project:
        raise SystemExit("set --project or WEATHERNEXT_PROJECT")
    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    inits = init_times(date.fromisoformat(args.start), date.fromisoformat(args.end), args.init_hour)
    ee = init_ee(args.project)
    res = pull(ee, inits, bands, _locations(), args.max_hours, args.out)
    written = sum(1 for _, s, _ in res if s == "written")
    missing = sum(1 for _, s, _ in res if s == "missing")
    print("Done: %d runs written, %d already saved, %d not available yet"
          % (written, len(res) - written - missing, missing))
    return res


if __name__ == "__main__":
    main()
