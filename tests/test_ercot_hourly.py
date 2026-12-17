from datetime import date

import pytest

import collect_ercot_hourly as c


def test_to_series_filters_facet_and_skips_bad_values():
    rows = [{"period": "2026-07-01T20", "fueltype": "WND", "value": 10000},
            {"period": "2026-07-01T20", "fueltype": "SUN", "value": 20000},
            {"period": "2026-07-01T21", "fueltype": "WND", "value": None},
            {"period": "2026-07-01T22", "fueltype": "WND", "value": "bad"}]
    assert c.to_series(rows, "fueltype", "WND") == {"2026-07-01T20": 10000.0}
    assert c.to_series(rows, "fueltype", "SUN") == {"2026-07-01T20": 20000.0}


def test_merge_computes_net_load_and_fills_night_solar():
    load = {"2026-07-01T05": 50000.0, "2026-07-01T20": 70000.0, "2026-07-02T05": 51000.0}
    wind = {"2026-07-01T05": 15000.0, "2026-07-01T20": 8000.0, "2026-07-02T05": 14000.0}
    solar = {"2026-07-01T20": 20000.0}          # no solar row at night on Jul 1, none at all on Jul 2
    rows = {r["utc_hour"]: r for r in c.merge_hourly(load, wind, solar)}
    assert rows["2026-07-01T20"]["net_load_mw"] == 42000.0
    assert rows["2026-07-01T05"]["solar_mw"] == 0.0           # solar live that day -> night = 0
    assert rows["2026-07-01T05"]["net_load_mw"] == 35000.0
    assert rows["2026-07-02T05"]["net_load_mw"] is None       # solar missing all day -> no net load


def test_max_ramp_finds_evening_rise():
    rows = [{"utc_hour": "2026-07-01T%02d" % h, "net_load_mw": v}
            for h, v in [(20, 40000), (21, 42000), (22, 47000), (23, 55000), (0, 54000)]]
    rise, end = c.max_ramp(rows, hours=3)
    assert rise == 15000 and end == "2026-07-01T23"


def test_max_ramp_needs_consecutive_hours():
    rows = [{"utc_hour": "2026-07-01T00", "net_load_mw": 1.0},
            {"utc_hour": "2026-07-01T05", "net_load_mw": 9.0}]
    assert c.max_ramp(rows, hours=3) == (None, None)


def test_month_chunks_cover_range_without_gaps():
    chunks = list(c.month_chunks(date(2025, 12, 15), date(2026, 2, 10)))
    assert chunks == [(date(2025, 12, 15), date(2025, 12, 31)),
                      (date(2026, 1, 1), date(2026, 1, 31)),
                      (date(2026, 2, 1), date(2026, 2, 10))]


def test_main_end_to_end_with_stubbed_fetch(tmp_path, monkeypatch):
    def fake_fetch(route, facets, s, e, *a):
        if route == "region-data":
            return [{"period": "2026-07-01T%02d" % h, "value": 60000 + 1000 * h} for h in range(24)]
        out = []
        for h in range(24):
            out.append({"period": "2026-07-01T%02d" % h, "fueltype": "WND", "value": 10000})
            if 12 <= h <= 23:
                out.append({"period": "2026-07-01T%02d" % h, "fueltype": "SUN", "value": 5000})
        return out
    monkeypatch.setattr(c, "_fetch", fake_fetch)
    out = tmp_path / "e.csv"
    s = c.main(["--start", "2026-07-01", "--end", "2026-07-01", "--out", str(out)])
    assert s["complete_hours"] == 24
    assert s["peak_load_mw"] == 83000.0
    assert out.read_text().splitlines()[0] == "utc_hour,load_mw,wind_mw,solar_mw,net_load_mw"


class _FlakySession:
    """Times out twice, then answers."""
    def __init__(self):
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        import requests
        self.calls += 1
        if self.calls <= 2:
            raise requests.exceptions.ReadTimeout("slow")

        class R:
            status_code = 200
        return R()


def test_get_retries_through_timeouts(monkeypatch):
    monkeypatch.setattr(c.time, "sleep", lambda s: None)
    sess = _FlakySession()
    r = c._get_with_retries(sess, "u", {})
    assert r.status_code == 200 and sess.calls == 3


def test_quarter_chunks_cover_range_without_gaps():
    chunks = list(c.month_chunks(date(2025, 11, 15), date(2026, 6, 10), months=3))
    assert chunks[0] == (date(2025, 11, 15), date(2026, 1, 31))
    assert chunks[1] == (date(2026, 2, 1), date(2026, 4, 30))
    assert chunks[-1] == (date(2026, 5, 1), date(2026, 6, 10))
