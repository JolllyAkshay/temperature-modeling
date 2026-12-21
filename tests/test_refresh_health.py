"""
Tests for the refresh's saved operator loads, newest-first fetching and
fail-loudly health report.

Run with:  pytest tests/test_refresh_health.py -v
"""

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import check_refresh_health as chk
import fetch_operator_actuals as foa

END = date(2026, 12, 20)


# ---------------------------------------------------------------------------
# fetch_operator_actuals: newest days first, archive merge
# ---------------------------------------------------------------------------

def test_per_day_fetches_newest_first_and_keeps_recent_days_on_timeout(monkeypatch):
    pd = pytest.importorskip("pandas")
    seen = []

    def fetch_day(ts):
        seen.append(ts.date())
        return pd.Series([1.0], index=[pd.Timestamp(ts, tz="UTC")])

    # The clock passes the deadline once three days have been fetched.
    monkeypatch.setattr(foa.time, "monotonic", lambda: 0.0 if len(seen) < 3 else 100.0)
    s = foa._per_day(fetch_day, END - timedelta(days=9), END, deadline=50.0)
    assert seen == [END, END - timedelta(days=1), END - timedelta(days=2)]
    assert sorted(i.date() for i in s.index) == seen[::-1]


def test_merge_archive_fresh_wins_and_old_days_fill_in(tmp_path):
    arch = tmp_path / "a.json"
    arch.write_text(json.dumps({"actual": {
        "ercot": {"2026-12-01": 50.0, "2026-12-10": 51.0, "2026-08-01": 40.0},
        "pjm": {"2026-12-05": 90.0},
    }}))
    fresh = {"ercot": {"2026-12-10": 52.0, "2026-12-19": 53.0}, "spp": {"2026-12-19": 30.0}}
    out = foa.merge_archive(fresh, str(arch), END, keep_days=90)
    assert out["ercot"] == {"2026-12-01": 50.0, "2026-12-10": 52.0, "2026-12-19": 53.0}
    assert out["pjm"] == {"2026-12-05": 90.0}           # kept though not fetched this run
    assert out["spp"] == {"2026-12-19": 30.0}
    assert list(out["ercot"]) == sorted(out["ercot"])


def test_merge_archive_missing_or_bad_file(tmp_path):
    fresh = {"ercot": {"2026-12-19": 53.0}}
    assert foa.merge_archive(fresh, str(tmp_path / "none.json"), END) == fresh
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert foa.merge_archive(fresh, str(bad), END) == fresh


def test_main_writes_out_and_archive(tmp_path, monkeypatch):
    arch = tmp_path / "arch.json"
    arch.write_text(json.dumps({"actual": {"ercot": {"2026-12-01": 50.0}}}))
    out = tmp_path / "out.json"
    monkeypatch.setattr(foa, "fetch_all",
                        lambda isos, s, e: {"ercot": {"2026-12-19": 53.0}})
    foa.main(["--isos", "ercot", "--end", "2026-12-19", "--days", "14",
              "--out", str(out), "--archive", str(arch)])
    for p in (out, arch):
        data = json.loads(p.read_text())
        assert data["actual"]["ercot"] == {"2026-12-01": 50.0, "2026-12-19": 53.0}


def test_level_factor_gets_enough_days_from_15_days_of_history():
    # ERCOT publishes about 14 days. One extra day in the archive is enough for
    # the level correction's 7 usable days (each needs the day and its 7-day lag).
    from temperature_modeling import level_correction as lc
    today = date(2026, 12, 21)
    for n_days, ok in ((14, False), (15, True)):
        have = {today - timedelta(days=k) for k in range(1, n_days + 1)}
        usable = [d for d in lc.window_days(today)
                  if d in have and d - timedelta(days=7) in have and d - timedelta(days=1) in have]
        assert (len(usable) >= lc.MIN_DAYS) is ok


# ---------------------------------------------------------------------------
# Health report and the final workflow check
# ---------------------------------------------------------------------------

@pytest.fixture
def pf(monkeypatch):
    import precache_forecasts as pf
    monkeypatch.setattr(pf, "REFRESH_PROBLEMS", {})
    monkeypatch.setattr(pf, "REFRESH_WARNINGS", {})
    return pf


def test_health_report_and_check(pf, tmp_path, capsys):
    path = tmp_path / "health.json"
    pf._problem("pjm", "no recent actual load: none of the 7 days before 2026-12-21")
    pf._problem("ercot", "skipped its level correction: only 6 usable days")
    pf._warning("spp", "level correction hit its cap: 1.1500 clamped to 1.1000")
    n = pf.write_health_report(["pjm", "caiso", "ercot", "spp"], path)
    assert n == 2
    out = capsys.readouterr().out
    assert "::error title=PJM forecast::no recent actual load" in out
    assert "::warning title=SPP forecast::level correction hit its cap" in out
    rep = json.loads(path.read_text())
    assert set(rep["problems"]) == {"pjm", "ercot"}
    assert chk.main([str(path)]) == 1
    assert "2 grid(s) need attention: ERCOT, PJM" in capsys.readouterr().out


def test_check_passes_with_only_warnings(pf, tmp_path):
    path = tmp_path / "health.json"
    pf._warning("spp", "level correction hit its cap")
    pf.write_health_report(["spp"], path)
    assert chk.main([str(path)]) == 0


def test_check_fails_without_report(tmp_path, capsys):
    assert chk.main([str(tmp_path / "missing.json")]) == 1
    assert "no health report" in capsys.readouterr().out
