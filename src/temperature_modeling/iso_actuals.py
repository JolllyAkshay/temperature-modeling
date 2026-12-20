"""
Actual load from the grid operators' own data, for days EIA didn't return.

Since the evening of 2026-12-18, EIA's API has refused GitHub Actions runners
(HTTP 403 "Access Denied" from its web front end), so refreshes had no actual
loads. fetch_operator_actuals.py, run by the workflows in its own virtualenv,
saves each operator's published load as UTC-day means in GW, scaled to EIA-930's
footprint. This module only reads that file, with the standard library, and
fills the gaps in an EIA comparison dict. EIA's own values always win.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, timedelta
from typing import Dict, Optional

log = logging.getLogger(__name__)

DEFAULT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "api_cache", "operator_actuals.json"
)


def load_operator_actuals(iso: str, path: Optional[str] = None) -> Dict[str, float]:
    """{UTC date string: GW} for one ISO, or {} if the file is missing or bad."""
    path = path or os.environ.get("OPERATOR_ACTUALS_PATH") or DEFAULT_PATH
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        vals = data.get("actual", {}).get(iso.lower(), {}) or {}
        return {str(k): float(v) for k, v in vals.items() if v is not None}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.warning("operator actuals at %s unreadable: %s", path, exc)
        return {}


def fill_missing_actuals(iso: str, comparison: dict, lookback_days: int,
                         today: Optional[date] = None,
                         path: Optional[str] = None) -> int:
    """
    Add operator values for days in the last `lookback_days` (to yesterday)
    that comparison["actual"] lacks. Returns the number of days added.
    """
    today = today or date.today()
    operator = load_operator_actuals(iso, path)
    if not operator:
        return 0
    actual = comparison.get("actual")
    if not isinstance(actual, dict):
        actual = comparison["actual"] = {}
    added = 0
    for k in range(lookback_days, 0, -1):
        d = (today - timedelta(days=k)).isoformat()
        if d not in actual and d in operator:
            actual[d] = operator[d]
            added += 1
    if added:
        comparison["actual"] = dict(sorted(actual.items()))
    return added
