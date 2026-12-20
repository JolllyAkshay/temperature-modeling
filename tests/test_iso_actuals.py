import importlib.util
import json
from datetime import date
from pathlib import Path

# Loaded from its file: iso_actuals uses only the standard library, and the
# scoreboard workflow runs these tests without the package's dependencies.
_P = Path(__file__).resolve().parents[1] / "src" / "temperature_modeling" / "iso_actuals.py"
_spec = importlib.util.spec_from_file_location("iso_actuals", _P)
iso_actuals = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(iso_actuals)


def _write(tmp_path, actual):
    p = tmp_path / "operator_actuals.json"
    p.write_text(json.dumps({"actual": actual}))
    return str(p)


def test_fills_only_missing_days(tmp_path):
    path = _write(tmp_path, {"pjm": {"2026-12-17": 99.0, "2026-12-18": 101.5, "2026-12-19": 103.2}})
    comp = {"actual": {"2026-12-17": 100.0}, "da_fcst": {}}
    n = iso_actuals.fill_missing_actuals("pjm", comp, 5, today=date(2026, 12, 20), path=path)
    assert n == 2
    assert comp["actual"] == {"2026-12-17": 100.0, "2026-12-18": 101.5, "2026-12-19": 103.2}


def test_respects_lookback_and_excludes_today(tmp_path):
    path = _write(tmp_path, {"miso": {"2026-12-01": 80.0, "2026-12-19": 82.0, "2026-12-20": 83.0}})
    comp = {"actual": {}, "da_fcst": {}}
    n = iso_actuals.fill_missing_actuals("MISO", comp, 3, today=date(2026, 12, 20), path=path)
    assert n == 1
    assert comp["actual"] == {"2026-12-19": 82.0}


def test_missing_or_bad_file_changes_nothing(tmp_path):
    comp = {"actual": {"2026-12-18": 50.0}}
    assert iso_actuals.fill_missing_actuals("ercot", comp, 5, path=str(tmp_path / "none.json")) == 0
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert iso_actuals.fill_missing_actuals("ercot", comp, 5, path=str(bad)) == 0
    assert comp == {"actual": {"2026-12-18": 50.0}}


def test_other_iso_not_used(tmp_path):
    path = _write(tmp_path, {"spp": {"2026-12-19": 35.0}})
    comp = {"actual": {}}
    assert iso_actuals.fill_missing_actuals("caiso", comp, 3, today=date(2026, 12, 20), path=path) == 0


def test_scoreboard_scores_against_operator_load_when_eia_fails(tmp_path, monkeypatch):
    import daily_scoreboard as sb

    def eia_refuses(*a, **k):
        raise SystemExit("EIA HTTP 403")

    monkeypatch.setattr(sb, "fetch_daily", eia_refuses)
    monkeypatch.setattr(sb, "ISOS", ["ercot"])
    (tmp_path / "forecast_archive.jsonl").write_text(json.dumps({
        "iso": "ercot", "issue_date": "2026-12-18",
        "forecasts": [{"date": "2026-12-19", "mean_mw": 50000}]}) + "\n")
    ops = _write(tmp_path, {"ercot": {"2026-12-19": 52.0}})
    rows = sb.main(["score", "--date", "2026-12-19", "--dir", str(tmp_path),
                    "--operator-actuals", ops])
    assert rows and rows[0]["actual_mw"] == 52000 and rows[0]["ours_err_pct"] == -3.85
    assert rows[0]["official_mw"] is None
