import json

import pytest

import daily_scoreboard as s


def _cache(dates_gw):
    return {"load": [{"date": d, "mean_load_gw": gw, "low_load_gw": gw - 1, "high_load_gw": gw + 1}
                     for d, gw in dates_gw]}


def test_snapshot_keeps_only_future_days():
    caches = {"pjm": _cache([("2026-12-16", 90.0), ("2026-12-17", 95.5), ("2026-12-18", 97.0)])}
    recs = s.snapshot_records(caches, "2026-12-16")
    assert len(recs) == 1
    assert [f["date"] for f in recs[0]["forecasts"]] == ["2026-12-17", "2026-12-18"]
    assert recs[0]["forecasts"][0]["mean_mw"] == 95500


def test_merge_archive_keeps_first_issue():
    a = [{"issue_date": "2026-12-16", "iso": "pjm", "forecasts": [{"date": "2026-12-17", "mean_mw": 1}]}]
    b = [{"issue_date": "2026-12-16", "iso": "pjm", "forecasts": [{"date": "2026-12-17", "mean_mw": 2}]},
         {"issue_date": "2026-12-16", "iso": "spp", "forecasts": [{"date": "2026-12-17", "mean_mw": 3}]}]
    merged, added = s.merge_archive(a, b)
    assert [r["iso"] for r in added] == ["spp"]
    assert s.day_ahead(merged, "pjm", "2026-12-17") == 1


def test_day_ahead_ignores_other_leads():
    arc = [{"issue_date": "2026-12-15", "iso": "pjm", "forecasts": [{"date": "2026-12-17", "mean_mw": 5}]}]
    assert s.day_ahead(arc, "pjm", "2026-12-17") is None


def test_daily_actual_and_official():
    rows = []
    for h in range(24):
        p = "2026-12-16T%02d" % h
        rows.append({"period": p, "type": "D", "value": 100})
        if h < 23:
            rows.append({"period": p, "type": "DF", "value": 110})
    rows.append({"period": "2026-12-17T00", "type": "D", "value": 999})
    out = s.daily_actual_and_official(rows, "2026-12-16")
    actual, official = out["2026-12-16"]
    assert actual == pytest.approx(100.0)
    assert official == pytest.approx(110.0)


def test_partial_day_is_not_scored():
    rows = [{"period": "2026-12-16T%02d" % h, "type": "D", "value": 100} for h in range(10)]
    assert s.daily_actual_and_official(rows, "2026-12-16") == {}


def test_score_rows_and_markdown():
    arc = [{"issue_date": "2026-12-15", "iso": "ercot", "forecasts": [{"date": "2026-12-16", "mean_mw": 51000}]}]
    daily = {"ercot": {"2026-12-16": (50000.0, 50500.0)},
             "pjm": {"2026-12-16": (90000.0, 91000.0)}}
    rows = s.score_rows(arc, "2026-12-16", daily)
    by = {r["iso"]: r for r in rows}
    assert by["ercot"]["ours_err_pct"] == pytest.approx(2.0)
    assert by["ercot"]["official_err_pct"] == pytest.approx(1.0)
    assert by["pjm"]["ours_mw"] is None
    md = s.render_markdown(rows, rows, "2026-12-16")
    assert "| ERCOT | 51000 | 50500 | 50000 | +2.00% | +1.00% |" in md
    assert "No archived day-ahead forecast for: PJM." in md


def test_rolling_mape_uses_days_with_both():
    rows = [
        {"date": "2026-12-15", "iso": "ercot", "ours_err_pct": 2.0, "official_err_pct": -1.0},
        {"date": "2026-12-16", "iso": "ercot", "ours_err_pct": -4.0, "official_err_pct": 3.0},
        {"date": "2026-12-16", "iso": "pjm", "ours_err_pct": None, "official_err_pct": 1.0},
        {"date": "2026-10-01", "iso": "ercot", "ours_err_pct": 50.0, "official_err_pct": 50.0},
    ]
    roll = s.rolling_mape(rows, "2026-12-16")
    assert roll == {"ercot": (3.0, 2.0, 2)}


def test_scoreboard_round_trip(tmp_path):
    rows = [{"date": "2026-12-16", "iso": "ercot", "issue_date": "2026-12-15", "ours_mw": 51000,
             "official_mw": None, "actual_mw": 50000, "ours_err_pct": 2.0, "official_err_pct": None}]
    p = tmp_path / "sb.csv"
    s.write_scoreboard(p, rows)
    back = s.read_scoreboard(p)
    assert back[0]["ours_mw"] == 51000.0 and back[0]["official_mw"] is None
    merged = s.merge_scoreboard(back, [dict(rows[0], ours_mw=52000)])
    assert len(merged) == 1 and merged[0]["ours_mw"] == 52000


def test_snapshot_command_appends_once(tmp_path):
    caches = tmp_path / "c"
    caches.mkdir()
    (caches / "ercot_forecast_cache.json").write_text(json.dumps(_cache([("2026-12-18", 50.0)])))
    out = tmp_path / "sb"
    args = ["snapshot", "--caches", str(caches), "--issue-date", "2026-12-17", "--dir", str(out)]
    assert len(s.main(args)) == 1
    assert len(s.main(args)) == 0
    assert len(s.read_archive(out / "forecast_archive.jsonl")) == 1


def test_missing_forecast_hour_is_not_scored_as_error():
    rows = []
    for h in range(24):
        p = "2026-12-16T%02d" % h
        load = 200 if h == 23 else 100  # evening peak hour
        rows.append({"period": p, "type": "D", "value": load})
        if h != 23:  # the forecast skips the peak hour but is perfect elsewhere
            rows.append({"period": p, "type": "DF", "value": load})
    actual, official = s.daily_actual_and_official(rows, "2026-12-16")["2026-12-16"]
    assert actual == pytest.approx(2500 / 24)
    assert official == pytest.approx(actual)


def test_markdown_flags_isos_that_are_not_like_for_like():
    arc = [{"issue_date": "2026-12-15", "iso": iso, "forecasts": [{"date": "2026-12-16", "mean_mw": 1000}]}
           for iso in ("caiso", "ercot")]
    daily = {"caiso": {"2026-12-16": (1000.0, 920.0)}, "ercot": {"2026-12-16": (1000.0, 1005.0)}}
    rows = s.score_rows(arc, "2026-12-16", daily)
    md = s.render_markdown(rows, rows, "2026-12-16")
    assert "| CAISO* |" in md
    assert "| ERCOT |" in md
    assert "Not a fair comparison" in md
    assert "- CAISO:" in md and "- ERCOT:" not in md
