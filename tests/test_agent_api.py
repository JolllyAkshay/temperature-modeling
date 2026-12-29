"""The agent's HTTP endpoints, without a model (GROQ_API_KEY unset)."""

import importlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "agent_data"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_DATA_DIR", str(FIX))
    monkeypatch.setenv("AGENT_LOG_PATH", str(tmp_path / "log.jsonl"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_REQUIRE_KEY", raising=False)
    sys.path.insert(0, str(ROOT))
    import agent_api
    importlib.reload(agent_api)
    return TestClient(agent_api.app)


def test_ask_without_model_answers_from_tools(client):
    r = client.post("/v1/ask", json={"question": "Why did PJM load change from 2026-12-11 to 2026-12-12?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "fallback" and body["fallback_reason"] == "no_model"
    assert "91.3 GW" in body["answer"]
    t = client.get(f"/v1/ask/{body['id']}/trace").json()
    assert t["steps"][0]["name"] == "explain_change" and "visitor" not in t


def test_ask_rejects_long_question(client):
    assert client.post("/v1/ask", json={"question": "x" * 600}).status_code == 400


def test_ask_can_require_key(client, monkeypatch):
    monkeypatch.setenv("AGENT_REQUIRE_KEY", "1")
    monkeypatch.setenv("GRID_API_KEYS", "k1")
    q = {"question": "Why did PJM load change from 2026-12-11 to 2026-12-12?"}
    assert client.post("/v1/ask", json=q).status_code == 401
    assert client.post("/v1/ask", json=q, headers={"X-API-Key": "k1"}).status_code == 200


def test_drivers_and_status(client):
    assert client.get("/v1/drivers/pjm/2026-12-14").json()["drivers"]["temperature"] == 7.6
    assert client.get("/v1/drivers/pjm/2026-01-01").status_code == 404
    assert client.get("/v1/series/nowhere").status_code == 400
    st = client.get("/v1/agent/status").json()
    assert st["model_ready"] is False and st["coverage"]["pjm"]["observed_last"] == "2026-12-19"


def test_forecast_api_still_serves_with_agent_included(monkeypatch):
    """api.py includes the agent router; its own routes are unchanged."""
    sys.path.insert(0, str(ROOT))
    import api
    paths = set(api.app.openapi()["paths"])
    assert {"/v1/forecast/{iso}", "/v1/ask", "/v1/series/{grid}"} <= paths
    c = TestClient(api.app)
    assert c.get("/health").status_code == 200
    assert c.get("/v1/agent/status").status_code == 200
