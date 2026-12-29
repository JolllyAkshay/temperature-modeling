"""The live dashboard still loads, and the agent routes ride along at /fastapi."""
import os
import sys

import pytest

pytest.importorskip("dash")
pytest.importorskip("a2wsgi")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def client():
    os.environ.setdefault("AGENT_DATA_DIR", os.path.join(ROOT, "tests", "fixtures", "agent_data"))
    import dashboard
    return dashboard.server.test_client()


def test_dashboard_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"_dash-config" in r.data or b"dash" in r.data.lower()


def test_dashboard_layout_builds(client):
    assert client.get("/_dash-layout").status_code == 200


def test_existing_api_still_served(client):
    r = client.get("/fastapi/openapi.json")
    assert r.status_code == 200
    paths = r.get_json()["paths"]
    assert "/v1/agent/status" in paths
    assert any(not p.startswith("/v1/ask") and "agent" not in p for p in paths)


def test_agent_status_through_dashboard(client):
    r = client.get("/fastapi/v1/agent/status")
    assert r.status_code == 200
    assert r.get_json()["model_ready"] is False
