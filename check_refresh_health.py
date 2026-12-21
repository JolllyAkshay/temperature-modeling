"""
Fail a forecast refresh run when any grid's forecast needs attention.

precache_forecasts.py writes api_cache/refresh_health.json with, per grid, the
problems that should fail the run (no forecast, no recent actual load, a
skipped level correction) and warnings that shouldn't (a level correction at
its cap). The refresh workflow runs this as its last step, after every upload,
so a bad grid turns the run red in the Actions tab without costing the others
their forecasts.

Usage:
    python check_refresh_health.py api_cache/refresh_health.json
"""

import json
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "api_cache/refresh_health.json"
    try:
        with open(path, encoding="utf-8") as fh:
            report = json.load(fh)
    except FileNotFoundError:
        print(f"::error title=Forecast refresh::no health report at {path}; "
              "the forecast step didn't finish")
        return 1
    problems = report.get("problems") or {}
    warnings = report.get("warnings") or {}
    for iso, reasons in sorted(warnings.items()):
        for r in reasons:
            print(f"warning  {iso.upper():6} {r}")
    if not problems:
        print(f"All {len(report.get('isos', []))} grids OK.")
        return 0
    for iso, reasons in sorted(problems.items()):
        for r in reasons:
            print(f"::error title={iso.upper()} forecast::{r}")
    print(f"{len(problems)} grid(s) need attention: {', '.join(sorted(i.upper() for i in problems))}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
