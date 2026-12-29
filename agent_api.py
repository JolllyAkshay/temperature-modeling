"""
The grid agent's HTTP endpoints, as a FastAPI router.

api.py includes this router, so on the Space it is served under
/fastapi/v1/... next to the forecast API. It also runs on its own:

    uvicorn agent_api:app --port 8002

Endpoints
  POST /v1/ask                  {"question", "history"?} -> answer, sources, checks
  GET  /v1/ask/{id}/trace       the full trace of one answer (tool calls, tokens)
  GET  /v1/series/{grid}        daily actual / our / operator load, for the chart
  GET  /v1/drivers/{grid}/{day} what pushed one day's load up or down
  GET  /v1/agent/status         data coverage, limits used today, model set up or not

Settings (environment)
  GROQ_API_KEY         the model answers only when this is set; without it
                       answers come from the tools alone (mode "fallback")
  AGENT_MODEL          default openai/gpt-oss-120b
  AGENT_DATA_DIR       saved history (default ./agent_data)
  AGENT_REQUIRE_KEY=1  require an X-API-Key from GRID_API_KEYS on /v1/ask,
                       for a private demo; off by default
  AGENT_PER_VISITOR_DAY, AGENT_PER_DAY, AGENT_TOKENS_PER_MINUTE  see limits.py
  LANGFUSE_*           optional traces, see tracing.py
"""

from __future__ import annotations

import hashlib
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent / "src"))

from temperature_modeling.agent import loop                      # noqa: E402
from temperature_modeling.agent.limits import Limits             # noqa: E402
from temperature_modeling.agent.llm import GroqChat              # noqa: E402
from temperature_modeling.agent.store import GRIDS, AgentStore   # noqa: E402
from temperature_modeling.agent.tools import run_tool            # noqa: E402
from temperature_modeling.agent.tracing import TraceLog, langfuse_enabled  # noqa: E402

router = APIRouter(tags=["agent"])

_state = {}


def _store() -> AgentStore:
    if "store" not in _state:
        _state["store"] = AgentStore()
    return _state["store"]


def _client():
    if "client" not in _state:
        _state["client"] = GroqChat()
    return _state["client"]


def _limits() -> Limits:
    if "limits" not in _state:
        _state["limits"] = Limits()
    return _state["limits"]


def _log() -> TraceLog:
    if "log" not in _state:
        _state["log"] = TraceLog()
    return _state["log"]


def _visitor(request: Request) -> str:
    ip = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip() or \
         (request.client.host if request.client else "")
    ua = request.headers.get("user-agent", "")
    salt = os.environ.get("USAGE_SALT", "grid-dashboard-usage-v1")
    return hashlib.sha256(f"{salt}|{ip}|{ua}".encode()).hexdigest()[:16]


class Turn(BaseModel):
    role: str
    content: str


class AskBody(BaseModel):
    question: str = Field(..., max_length=2000)
    history: Optional[List[Turn]] = None


@router.post("/v1/ask")
def ask(body: AskBody, request: Request, x_api_key: Optional[str] = Header(None)):
    if os.environ.get("AGENT_REQUIRE_KEY") == "1":
        keys = {k.strip() for k in os.environ.get("GRID_API_KEYS", "").split(",") if k.strip()}
        if not x_api_key or x_api_key not in keys:
            raise HTTPException(401, "This demo needs an X-API-Key header.")
    try:
        return loop.ask(body.question, _store(), client=_client(), limits=_limits(),
                        visitor=_visitor(request),
                        history=[t.model_dump() for t in (body.history or [])],
                        trace_log=_log())
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/v1/ask/{rid}/trace")
def trace(rid: str):
    rec = _log().get(rid)
    if not rec:
        raise HTTPException(404, "No trace with that id on this server.")
    rec = dict(rec)
    rec.pop("visitor", None)
    return rec


def _grid(grid: str) -> str:
    g = grid.lower().replace("-", "")
    if g not in GRIDS:
        raise HTTPException(400, f"Unknown grid {grid!r}. Use one of {', '.join(GRIDS)}.")
    return g


@router.get("/v1/series/{grid}")
def series(grid: str, days: int = 45):
    g = _grid(grid)
    days = max(7, min(days, 120))
    today = date.today()
    start = (today - timedelta(days=days)).isoformat()
    end = (today + timedelta(days=15)).isoformat()
    rows = _store().series(g, start, end)
    return {"grid": g, "unit": "MW", "today": today.isoformat(), "days": rows,
            "coverage": _store().coverage(g)}


@router.get("/v1/drivers/{grid}/{day}")
def drivers(grid: str, day: str):
    res = run_tool(_store(), "get_drivers", {"grid": _grid(grid), "day": day})
    if "error" in res:
        raise HTTPException(404, res["error"])
    return res


@router.get("/v1/agent/status")
def status():
    st = _store()
    return {
        "model": _client().model,
        "model_ready": _client().available,
        "tracing": "langfuse" if langfuse_enabled() else "json_lines",
        "limits": _limits().status(),
        "coverage": {g: st.coverage(g) for g in GRIDS},
    }


# Standalone app (local runs, tests, screenshots). On the Space, api.py
# includes `router` instead.
app = FastAPI(title="Grid agent", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])
app.include_router(router)
