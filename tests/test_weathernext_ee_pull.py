from datetime import date, datetime, timezone

import pytest

import weathernext_ee_pull as m


def test_init_times_clip_to_first_day_and_hour():
    out = m.init_times(date(2023, 12, 31), date(2024, 1, 2), 6)
    assert [t.isoformat() for t in out] == ["2024-01-01T06:00:00+00:00", "2024-01-02T06:00:00+00:00"]
    with pytest.raises(ValueError):
        m.init_times(date(2024, 1, 1), date(2024, 1, 1), 24)


def test_rows_from_features_adds_valid_time_and_sorts():
    init = datetime(2026, 12, 15, 0, tzinfo=timezone.utc)
    info = {"features": [
        {"properties": {"label": "B", "lat": 1.0, "lon": 2.0, "forecast_hour": 2,
                        "temperature_2m_mean": 290.0}},
        {"properties": {"label": "A", "lat": 3.0, "lon": 4.0, "forecast_hour": 25,
                        "temperature_2m_mean": 280.0}},
        {"properties": {"label": "A", "forecast_hour": None}},
    ]}
    rows = m.rows_from_features(info, init, ["temperature_2m_mean"])
    assert [r["label"] for r in rows] == ["A", "B"]
    assert rows[0]["valid_time"] == "2026-12-16T01:00Z"
    assert rows[1]["temperature_2m_mean"] == 290.0


class FakeEE:
    """Just enough of the ee API for sample_run, recording what was asked."""

    def __init__(self, info):
        self.info = info
        self.calls = []
        fake = self

        class Obj:
            def __init__(self, *a, **k):
                fake.calls.append((type(self).__name__, a, k))

            def __getattr__(self, name):
                def f(*a, **k):
                    fake.calls.append((name, a, k))
                    return self
                return f

            def getInfo(self):
                return fake.info

        class Filter:
            @staticmethod
            def lte(name, value):
                fake.calls.append(("lte", (name, value), {}))
                return ("lte", name, value)

        class Reducer:
            @staticmethod
            def first():
                return "first"

        class Geometry:
            @staticmethod
            def Point(xy):
                return ("pt", tuple(xy))

        self.Date = type("Date", (Obj,), {})
        self.ImageCollection = type("ImageCollection", (Obj,), {})
        self.FeatureCollection = type("FeatureCollection", (Obj,), {})
        self.Feature = type("Feature", (Obj,), {})
        self.Filter = Filter
        self.Reducer = Reducer
        self.Geometry = Geometry


def test_pull_writes_once_and_skips_missing(tmp_path):
    init = datetime(2026, 12, 15, 0, tzinfo=timezone.utc)
    info = {"features": [{"properties": {"label": "X", "lat": 1, "lon": 2, "forecast_hour": 1,
                                         "temperature_2m_mean": 300.0}}]}
    ee = FakeEE(info)
    locs = [{"label": "X", "lat": 1, "lon": 2, "weight": 1}]
    res = m.pull(ee, [init], ["temperature_2m_mean"], locs, 48, tmp_path, log=lambda *_: None)
    assert res == [(init, "written", 1)]
    assert ("ImageCollection", (m.COLLECTION,), {}) in ee.calls
    assert ("lte", ("forecast_hour", 48), {}) in ee.calls
    text = (tmp_path / "2026-12-15T00.csv").read_text()
    assert text.splitlines()[0].startswith("init_time,label,lat,lon,forecast_hour,valid_time")
    res2 = m.pull(ee, [init], ["temperature_2m_mean"], locs, 48, tmp_path, log=lambda *_: None)
    assert res2 == [(init, "exists", 0)]
    empty = FakeEE({"features": []})
    later = datetime(2026, 12, 16, 0, tzinfo=timezone.utc)
    assert m.pull(empty, [later], ["temperature_2m_mean"], locs, 48, tmp_path,
                  log=lambda *_: None) == [(later, "missing", 0)]
    assert not (tmp_path / "2026-12-16T00.csv").exists()
