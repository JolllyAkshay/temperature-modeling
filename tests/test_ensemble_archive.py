import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import archive_ensemble_members as aem  # noqa: E402


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_load_locations_reads_all_isos():
    locs = aem.load_locations(REPO)
    assert set(locs) == set(aem.ISOS)
    for iso, items in locs.items():
        assert len(items) >= 5, iso
        for l in items:
            assert -90 <= l["lat"] <= 90 and -180 <= l["lon"] <= 180
            assert l["weight"] > 0


def test_split_member_key():
    assert aem.split_member_key("temperature_2m") == ("temperature_2m", 0)
    assert aem.split_member_key("temperature_2m_member07") == ("temperature_2m", 7)
    assert aem.split_member_key("dew_point_2m_member50") == ("dew_point_2m", 50)


def _fake_obj(n_members=3, hours=6):
    times = [f"2026-12-19T{h:02d}:00" for h in range(hours)]
    hourly = {"time": times}
    for var in aem.VARIABLES:
        hourly[var] = [float(h) for h in range(hours)]
        for m in range(1, n_members):
            hourly[f"{var}_member{m:02d}"] = [float(h + m) for h in range(hours)]
    return {"hourly": hourly}


def test_parse_location_keeps_step_and_members():
    loc = {"label": "A", "lat": 1.0, "lon": 2.0, "weight": 0.5}
    rows = aem.parse_location(_fake_obj(3, 6), "pjm", loc, step_hours=3)
    assert aem.count_members(rows) == 3
    assert sorted({r["time"][11:13] for r in rows}) == ["00", "03"]
    r = [x for x in rows if x["member"] == 2 and x["time"].endswith("03:00")][0]
    assert r["temperature_2m"] == 5.0 and r["weight"] == 0.5 and r["iso"] == "pjm"


def test_parse_location_drops_all_null_rows():
    obj = _fake_obj(2, 3)
    for k in obj["hourly"]:
        if k != "time":
            obj["hourly"][k] = [None, None, None]
    assert aem.parse_location(obj, "pjm", {"label": "A", "lat": 0, "lon": 0, "weight": 1},
                              step_hours=1) == []


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


class _Session:
    """Rejects the first model id and the run parameter, accepts the rest."""

    def __init__(self, n_locs):
        self.n_locs = n_locs
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        if params["models"] == "bad_id":
            return _Resp(400, text="unknown model")
        if "run" in params:
            return _Resp(400, text="run not supported")
        return _Resp(200, [_fake_obj(4, 6) for _ in range(len(params["latitude"].split(",")))])


def test_archive_model_falls_back_to_working_id_and_latest_run(monkeypatch):
    monkeypatch.setattr(aem.time, "sleep", lambda s: None)
    locations = {"pjm": [{"label": "A", "lat": 1, "lon": 2, "weight": 1.0},
                         {"label": "B", "lat": 3, "lon": 4, "weight": 1.0}],
                 "ercot": [{"label": "C", "lat": 5, "lon": 6, "weight": 1.0}]}
    sess = _Session(2)
    rows, info = aem.archive_model(sess, "x", ["bad_id", "good_id"], locations,
                                   ["pjm", "ercot"], 15, 3, "2026-12-19T00:00", 0)
    assert info["model_id"] == "good_id"
    assert info["run_used"] == "latest"
    assert set(info["isos"]) == {"pjm", "ercot"}
    assert aem.count_members(rows) == 4
    assert {r["location"] for r in rows} == {"A", "B", "C"}


def test_get_with_retry_retries_429(monkeypatch):
    monkeypatch.setattr(aem.time, "sleep", lambda s: None)
    seq = [_Resp(429, text="slow down"), _Resp(200, {"ok": 1})]

    class S:
        def get(self, url, params, timeout):
            return seq.pop(0)

    assert aem.get_with_retry(S(), {}) == {"ok": 1}


def test_write_parquet_roundtrip(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    loc = {"label": "A", "lat": 1.0, "lon": 2.0, "weight": 0.5}
    rows = aem.parse_location(_fake_obj(3, 6), "pjm", loc, step_hours=3)
    path = tmp_path / "x.parquet"
    assert aem.write_parquet(rows, str(path)) == len(rows)
    df = pd.read_parquet(path)
    assert set(aem.VARIABLES) <= set(df.columns)
    assert df["member"].nunique() == 3


def test_daily_limit_raises_quota_exhausted(monkeypatch):
    monkeypatch.setattr(aem.time, "sleep", lambda s: None)

    class S:
        def get(self, url, params, timeout):
            return _Resp(429, text='{"reason":"Daily API request limit exceeded."}')

    with pytest.raises(aem.QuotaExhausted):
        aem.get_with_retry(S(), {"models": "x"})


def test_hourly_limit_waits_once_then_continues(monkeypatch):
    waits = []
    monkeypatch.setattr(aem.time, "sleep", lambda s: waits.append(s))
    monkeypatch.setitem(aem._HOUR_WAITS, "left", 1)
    seq = [_Resp(429, text='{"reason":"Hourly API request limit exceeded."}'),
           _Resp(200, {"ok": 2})]

    class S:
        def get(self, url, params, timeout):
            return seq.pop(0)

    assert aem.get_with_retry(S(), {"models": "x"}) == {"ok": 2}
    assert waits and waits[0] >= 60
