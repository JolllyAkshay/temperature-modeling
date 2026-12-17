from datetime import date

import pytest

import benchmark_official_forecast as b


def _rows(day, n_hours, d_mw, df_mw, start_hour=0):
    rows = []
    for h in range(start_hour, start_hour + n_hours):
        p = "%sT%02d" % (day, h)
        rows.append({"period": p, "type": "D", "value": d_mw})
        rows.append({"period": p, "type": "DF", "value": df_mw})
    return rows


def test_daily_pairs_matches_hours_and_drops_thin_days():
    rows = _rows("2026-03-01", 24, 100.0, 110.0) + _rows("2026-03-02", 10, 100.0, 90.0)
    daily = b.daily_pairs(b.hourly_by_type(rows), min_hours=22)
    assert set(daily) == {date(2026, 3, 1)}
    assert daily[date(2026, 3, 1)] == (110.0, 100.0)


def test_unmatched_hours_do_not_bias_the_mean():
    rows = _rows("2026-03-01", 24, 100.0, 100.0)
    # A forecast-only hour with a wild value and an actual-only hour must be ignored.
    rows.append({"period": "2026-03-01T99", "type": "DF", "value": 1e9})
    rows = [r for r in rows if not (r["period"] == "2026-03-01T05" and r["type"] == "DF")]
    daily = b.daily_pairs(b.hourly_by_type(rows), min_hours=22)
    assert daily[date(2026, 3, 1)] == (100.0, 100.0)


def test_bad_values_are_skipped():
    rows = [{"period": "2026-03-01T00", "type": "D", "value": None},
            {"period": "2026-03-01T01", "type": "D", "value": "x"},
            {"period": "", "type": "D", "value": 1}]
    assert b.hourly_by_type(rows) == {}


def test_metrics_match_definitions():
    m = b.metrics([(110.0, 100.0), (90.0, 100.0)])
    assert m["n"] == 2
    assert m["mape"] == pytest.approx(10.0)
    assert m["mae"] == pytest.approx(10.0)
    assert m["bias"] == pytest.approx(0.0)


def test_score_window_uses_only_held_out_days():
    daily = {date(2026, 1, 1): (200.0, 100.0), date(2026, 2, 1): (101.0, 100.0)}
    m = b.score_window(daily, date(2026, 1, 15), date(2026, 3, 1))
    assert m["n"] == 1 and m["mape"] == pytest.approx(1.0)


def test_comparison_rows_merge_skill_json():
    skill = [{"iso": "pjm", "window": ["2026-01-01", "2026-05-31"],
              "perfect_foresight": {"mape": 0.9},
              "by_lead": {"1": {"mape": 1.23}, "7": {"mape": 2.92}}}]
    official = {"pjm": {"mape": 1.5, "n": 140}}
    rows = b.comparison_rows(skill, official)
    assert rows == [{"iso": "pjm", "window": ["2026-01-01", "2026-05-31"],
                     "official_day_ahead_mape": 1.5, "official_n": 140,
                     "ours_day1_mape": 1.23, "ours_day7_mape": 2.92,
                     "ours_perfect_weather_mape": 0.9}]


def test_cli_end_to_end_with_stubbed_fetch(tmp_path, monkeypatch):
    rows = _rows("2026-01-02", 24, 100.0, 102.0) + _rows("2026-01-03", 24, 100.0, 98.0)
    monkeypatch.setattr(b, "fetch_eia_hourly", lambda *a, **k: rows)
    skill = tmp_path / "skill.json"
    skill.write_text('[{"iso": "ercot", "window": ["2026-01-01", "2026-01-31"], '
                     '"perfect_foresight": null, "by_lead": {"1": {"mape": 1.0}}}]')
    out = b.main(["--skill-json", str(skill), "--json-out", str(tmp_path / "o.json")])
    assert out["official"]["ercot"]["mape"] == pytest.approx(2.0)
    assert out["comparison"][0]["ours_day1_mape"] == 1.0
    assert (tmp_path / "o.json").exists()


def test_all_seven_isos_have_respondents():
    assert set(b.ALL_ISOS) == {"pjm", "caiso", "ercot", "miso", "nyiso", "isone", "spp"}


def test_get_retries_through_timeouts(monkeypatch):
    import requests
    import benchmark_official_forecast as b

    class S:
        calls = 0

        def get(self, url, params=None, timeout=None):
            S.calls += 1
            if S.calls <= 2:
                raise requests.exceptions.ConnectionError("reset")

            class R:
                status_code = 200
            return R()

    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    assert b._get_with_retries(S(), "u", {}, "PJM").status_code == 200
    assert S.calls == 3


def test_bias_breakdown_spots_a_steady_footprint_offset():
    from benchmark_official_forecast import bias_breakdown
    hourly = {"D": {}, "DF": {}}
    for day in ("2026-01-05", "2026-07-05"):
        for h in range(24):
            p = "%sT%02d" % (day, h)
            a = 1000.0 + 10 * h
            hourly["D"][p] = a
            hourly["DF"][p] = a * 1.1
    hourly["D"]["2026-07-06T00"] = 900.0  # a demand hour with no forecast
    b = bias_breakdown(hourly)
    assert round(b["ratio_median"], 6) == 1.1
    assert round(b["ratio_p10"], 6) == 1.1
    assert abs(b["coverage"] - 48 / 49) < 1e-9
    assert set(b["bias_pct_by_month"]) == {"2026-01", "2026-07"}
    assert all(abs(v - 10.0) < 1e-9 for v in b["bias_pct_by_month"].values())
    assert len(b["bias_pct_by_utc_hour"]) == 24


def test_bias_breakdown_empty_without_matches():
    from benchmark_official_forecast import bias_breakdown
    assert bias_breakdown({"D": {"2026-01-01T00": 5.0}}) is None
