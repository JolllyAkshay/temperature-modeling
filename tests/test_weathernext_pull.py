import json
from datetime import date, datetime, timezone

import pytest

import weathernext_pull as w

LOCS = [{"label": "Houston TX", "lat": 29.76, "lon": -95.37, "weight": 1.0},
        {"label": "Dallas TX", "lat": 32.78, "lon": -96.80, "weight": 1.0}]
TABLE = "my-sandbox.wn.weathernext_3_0_0_0p1deg"


class FakeBQ:
    """Stands in for the google.cloud.bigquery module."""

    class QueryJobConfig:
        def __init__(self, query_parameters=None, dry_run=False, use_query_cache=True):
            self.query_parameters = query_parameters
            self.dry_run = dry_run
            self.use_query_cache = use_query_cache
            self.maximum_bytes_billed = None

    @staticmethod
    def ScalarQueryParameter(name, kind, value):
        return (name, kind, value)


class FakeRow(dict):
    def items(self):
        return super().items()


class FakeJob:
    def __init__(self, processed, rows=(), billed=None):
        self.total_bytes_processed = processed
        self.total_bytes_billed = billed
        self._rows = rows

    def result(self):
        return [FakeRow(r) for r in self._rows]


class FakeClient:
    def __init__(self, processed):
        self.processed = processed
        self.calls = []

    def query(self, sql, job_config=None):
        self.calls.append(job_config)
        if job_config.dry_run:
            return FakeJob(self.processed)
        init = job_config.query_parameters[0][2]
        rows = [{"init_time": init, "label": "Houston TX", "cell_lat": 29.8, "cell_lon": -95.4,
                 "valid_time": init, "hours": 1, "temperature_2m_mean": 290.0,
                 "wind_speed_10m_mean": 4.0}]
        return FakeJob(self.processed, rows, billed=w.billed_estimate(self.processed))


def test_query_filters_on_partition_and_cluster_keys():
    sql = w.build_query(TABLE, ["temperature_2m_mean"], LOCS, 8000, 120)
    assert "t.init_time = @init_time" in sql
    assert "ST_DWITHIN(t.geography" in sql
    assert "ST_INTERSECTS(t.geography, ST_GEOGFROMTEXT('POLYGON((" in sql
    assert "f.hours <= 120" in sql
    assert "SELECT *" not in sql
    assert "f.temperature_2m_mean" in sql and "wind" not in sql


def test_rejects_unsafe_names():
    with pytest.raises(ValueError):
        w.build_query(TABLE, ["x; DROP TABLE y"], LOCS, 8000, 120)
    with pytest.raises(ValueError):
        w.check_table("only.two")


def test_billed_estimate_minimum_and_rounding():
    assert w.billed_estimate(0) == 10 * 1024 ** 2
    assert w.billed_estimate(10 * 1024 ** 2 + 1) == 11 * 1024 ** 2


def test_budget_resets_each_month(tmp_path):
    p = tmp_path / "budget.json"
    p.write_text(json.dumps({"month": "2026-11", "bytes": 999}))
    b = w.Budget(p, 1000, today=date(2026, 12, 2))
    assert b.used == 0
    b.record(400)
    b2 = w.Budget(p, 1000, today=date(2026, 12, 20))
    assert b2.used == 400 and not b2.allows(700) and b2.allows(600)


def test_pull_saves_and_counts(tmp_path):
    client = FakeClient(processed=2 * w.GIB)
    out = w.pull(client, FakeBQ, TABLE, w.DEFAULT_VARIABLES, date(2026, 1, 1), date(2026, 1, 2),
                 tmp_path, cap_bytes=10 * w.GIB, locations=LOCS, today=date(2026, 12, 17), log=lambda *_: None)
    assert [o["status"] for o in out] == ["saved", "saved"]
    assert (tmp_path / "2026-01-01.csv").exists()
    budget = json.loads((tmp_path / "budget.json").read_text())
    assert budget["bytes"] == 4 * w.GIB and budget["queries"] == 2
    real = [c for c in client.calls if not c.dry_run]
    assert real[0].maximum_bytes_billed == 10 * w.GIB
    assert real[1].maximum_bytes_billed == 8 * w.GIB
    assert client.calls[0].query_parameters[0][2] == datetime(2026, 1, 1, 0, tzinfo=timezone.utc)


def test_pull_stops_before_crossing_cap(tmp_path):
    client = FakeClient(processed=4 * w.GIB)
    out = w.pull(client, FakeBQ, TABLE, w.DEFAULT_VARIABLES, date(2026, 1, 1), date(2026, 1, 5),
                 tmp_path, cap_bytes=10 * w.GIB, locations=LOCS, today=date(2026, 12, 17), log=lambda *_: None)
    assert [o["status"] for o in out] == ["saved", "saved", "over_budget"]
    assert sum(1 for c in client.calls if not c.dry_run) == 2


def test_dry_run_only_runs_no_real_query(tmp_path):
    client = FakeClient(processed=1 * w.GIB)
    out = w.pull(client, FakeBQ, TABLE, w.DEFAULT_VARIABLES, date(2026, 1, 1), date(2026, 1, 3),
                 tmp_path, cap_bytes=10 * w.GIB, locations=LOCS, today=date(2026, 12, 17),
                 dry_run_only=True, log=lambda *_: None)
    assert [o["status"] for o in out] == ["dry_run"] * 3
    assert all(c.dry_run for c in client.calls)
    assert not (tmp_path / "budget.json").exists()


def test_already_saved_day_is_not_queried(tmp_path):
    (tmp_path / "2026-01-01.csv").write_text("x\n")
    client = FakeClient(processed=1 * w.GIB)
    out = w.pull(client, FakeBQ, TABLE, w.DEFAULT_VARIABLES, date(2026, 1, 1), date(2026, 1, 1),
                 tmp_path, cap_bytes=10 * w.GIB, locations=LOCS, today=date(2026, 12, 17), log=lambda *_: None)
    assert out == [{"init": "2026-01-01", "status": "already_saved"}]
    assert client.calls == []


def test_cli_refuses_cap_at_or_over_free_tier(monkeypatch):
    monkeypatch.setattr(w, "_client", lambda project: (FakeClient(1), FakeBQ))
    with pytest.raises(SystemExit):
        w.main(["--project", "p", "--table", TABLE, "pull", "--start", "2026-01-01",
                "--end", "2026-01-01", "--monthly-cap-gib", "1024"])


def test_bbox_covers_points_with_padding():
    wkt = w.bbox_wkt(LOCS, 8000)
    nums = [float(x) for x in wkt.replace("POLYGON((", "").replace("))", "").replace(",", " ").split()]
    lons, lats = nums[0::2], nums[1::2]
    assert min(lons) < -96.80 and max(lons) > -95.37
    assert min(lats) < 29.76 and max(lats) > 32.78
