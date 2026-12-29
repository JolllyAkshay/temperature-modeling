"""
Reads the agent's saved history from one folder:

  runs/<iso>.jsonl       one line per forecast refresh (drivers.run_record)
  observed/<iso>.jsonl   one line per past day (drivers.observed_days)
  scoreboard.csv         the daily scoreboard: our and the operator's
                         day-ahead forecast next to the actual

agent_history.py writes these files. The store only reads them, so a
missing file just means less to answer from.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

GRIDS = ("pjm", "caiso", "ercot", "miso", "nyiso", "isone", "spp")
GRID_NAMES = {
    "pjm": "PJM", "caiso": "CAISO", "ercot": "ERCOT", "miso": "MISO",
    "nyiso": "NYISO", "isone": "ISO-NE", "spp": "SPP",
}

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "agent_data"


def _read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _num(v) -> Optional[float]:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


class AgentStore:
    def __init__(self, data_dir: Optional[os.PathLike] = None):
        self.dir = Path(data_dir or os.environ.get("AGENT_DATA_DIR") or DEFAULT_DIR)
        self._cache: Dict[str, object] = {}
        self._mtimes: Dict[str, float] = {}

    # Files are re-read when they change on disk, so a running API picks up
    # the daily history without a restart.
    def _load(self, key: str, path: Path, reader):
        mtime = path.stat().st_mtime if path.exists() else -1.0
        if self._mtimes.get(key) != mtime:
            self._cache[key] = reader(path)
            self._mtimes[key] = mtime
        return self._cache[key]

    def runs(self, iso: str) -> List[dict]:
        rows = self._load(f"runs:{iso}", self.dir / "runs" / f"{iso}.jsonl", _read_jsonl)
        return sorted(rows, key=lambda r: r.get("issued_at", ""))

    def observed(self, iso: str) -> Dict[str, dict]:
        rows = self._load(f"obs:{iso}", self.dir / "observed" / f"{iso}.jsonl", _read_jsonl)
        return {r["date"]: r for r in rows if "date" in r}

    def scoreboard(self, iso: str) -> Dict[str, dict]:
        def read(path: Path):
            if not path.exists():
                return []
            with path.open(encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
        rows = self._load("scoreboard", self.dir / "scoreboard.csv", read)
        out = {}
        for r in rows:
            if r.get("iso") == iso and r.get("date"):
                out[r["date"]] = r   # later rows for the same day win
        return out

    def latest_run(self, iso: str) -> Optional[dict]:
        runs = self.runs(iso)
        return runs[-1] if runs else None

    def forecast_day(self, iso: str, day: str) -> Optional[dict]:
        """The newest saved forecast of `day`, with its run's issue time."""
        for run in reversed(self.runs(iso)):
            for d in run.get("days", []):
                if d.get("date") == day:
                    return {**d, "issued_at": run.get("issued_at"),
                            "level_factor": run.get("level_factor")}
        return None

    def series(self, iso: str, start: str, end: str) -> List[dict]:
        """Daily rows from start to end (ISO dates, inclusive), in MW:
        actual, our day-ahead forecast, the operator's day-ahead forecast and,
        for days ahead, the latest forecast."""
        obs, sb = self.observed(iso), self.scoreboard(iso)
        latest = {d["date"]: d for d in (self.latest_run(iso) or {}).get("days", [])}
        days = sorted({*obs, *sb, *latest})
        out = []
        for day in days:
            if not (start <= day <= end):
                continue
            o, s, f = obs.get(day, {}), sb.get(day, {}), latest.get(day, {})
            actual = o.get("actual_mw")
            if actual is None:
                actual = _num(s.get("actual_mw"))
            out.append({
                "date": day,
                "actual_mw": actual,
                "ours_day_ahead_mw": _num(s.get("ours_mw")),
                "operator_day_ahead_mw": _num(s.get("official_mw")),
                "latest_forecast_mw": f.get("mean_mw"),
            })
        return out

    def coverage(self, iso: str) -> dict:
        obs = sorted(self.observed(iso))
        run = self.latest_run(iso)
        return {
            "observed_first": obs[0] if obs else None,
            "observed_last": obs[-1] if obs else None,
            "latest_run": run.get("issued_at") if run else None,
            "forecast_days": [d["date"] for d in (run or {}).get("days", [])][:1]
                             + [d["date"] for d in (run or {}).get("days", [])][-1:],
        }
