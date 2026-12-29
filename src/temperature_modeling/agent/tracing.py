"""
A record of every question: one JSON line per question, and, when Langfuse
keys are set, the same trace sent to Langfuse over OpenTelemetry.

JSON lines go to AGENT_LOG_PATH (default api_cache/agent_log.jsonl). Each
holds the question, a salted hash of the visitor, every tool call with its
arguments, result size and time, the model, tokens, the answer, the checks
and the total time.

Langfuse is optional and off unless these are set:
  LANGFUSE_SECRET_KEY   sk-lf-...
  LANGFUSE_PROJECT_ID   the project's id
  LANGFUSE_HOST         default https://cloud.langfuse.com (us.cloud... for US)
Spans go to <host>/api/public/otel/v1/traces as OTLP/HTTP JSON, in a
background thread; a failure is logged and never reaches the user.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger(__name__)

DEFAULT_LOG = Path(__file__).resolve().parents[3] / "api_cache" / "agent_log.jsonl"


class TraceLog:
    def __init__(self, path: Optional[os.PathLike] = None):
        self.path = Path(path or os.environ.get("AGENT_LOG_PATH") or DEFAULT_LOG)
        self._lock = threading.Lock()
        self._recent = {}

    def write(self, record: dict) -> None:
        self._recent[record["id"]] = record
        if len(self._recent) > 200:
            self._recent.pop(next(iter(self._recent)))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, default=str)
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            log.exception("agent log write failed")
        try:
            send_langfuse(record)
        except Exception:
            log.exception("langfuse export failed")

    def get(self, rid: str) -> Optional[dict]:
        if rid in self._recent:
            return self._recent[rid]
        try:
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    if rid in line:
                        rec = json.loads(line)
                        if rec.get("id") == rid:
                            return rec
        except FileNotFoundError:
            pass
        return None


# --------------------------------------------------------------------------
# Langfuse over OpenTelemetry (no SDK)
# --------------------------------------------------------------------------

def langfuse_enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_SECRET_KEY") and os.environ.get("LANGFUSE_PROJECT_ID"))


def _attr(k, v):
    if isinstance(v, bool):
        return {"key": k, "value": {"boolValue": v}}
    if isinstance(v, int):
        return {"key": k, "value": {"intValue": str(v)}}
    if isinstance(v, float):
        return {"key": k, "value": {"doubleValue": v}}
    if not isinstance(v, str):
        v = json.dumps(v, default=str)
    return {"key": k, "value": {"stringValue": v[:20000]}}


def build_otlp(record: dict) -> dict:
    """OTLP/HTTP JSON for one question: a root agent span, a span per model
    call and per tool call. Times come from the record's ms offsets."""
    trace_id = secrets.token_hex(16)
    root_id = secrets.token_hex(8)
    start = int(record["started_ns"])
    end = start + int(record["ms"]) * 1_000_000
    common = [_attr("langfuse.trace.name", "grid-agent"),
              _attr("langfuse.user.id", record.get("visitor", "")),
              _attr("langfuse.trace.tags", ["grid-agent", record.get("mode", "")])]
    spans = [{
        "traceId": trace_id, "spanId": root_id, "name": "ask",
        "kind": 1, "startTimeUnixNano": str(start), "endTimeUnixNano": str(end),
        "attributes": common + [
            _attr("langfuse.observation.type", "agent"),
            _attr("langfuse.observation.input", record.get("question", "")),
            _attr("langfuse.observation.output", record.get("answer", "")),
            _attr("langfuse.observation.metadata.mode", record.get("mode", "")),
            _attr("langfuse.observation.metadata.checks", record.get("checks", {})),
        ],
    }]
    for step in record.get("steps", []):
        s = start + int(step.get("at_ms", 0)) * 1_000_000
        e = s + int(step.get("ms", 0)) * 1_000_000
        if step["type"] == "model":
            attrs = [_attr("langfuse.observation.type", "generation"),
                     _attr("gen_ai.request.model", record.get("model", "")),
                     _attr("gen_ai.usage.input_tokens", int(step.get("input_tokens", 0))),
                     _attr("gen_ai.usage.output_tokens", int(step.get("output_tokens", 0))),
                     _attr("langfuse.observation.output", step.get("output", ""))]
            name = "model"
        else:
            attrs = [_attr("langfuse.observation.type", "tool"),
                     _attr("langfuse.observation.input", step.get("args", {})),
                     _attr("langfuse.observation.output", step.get("result", {}))]
            name = step.get("name", "tool")
        spans.append({"traceId": trace_id, "spanId": secrets.token_hex(8),
                      "parentSpanId": root_id, "name": name, "kind": 1,
                      "startTimeUnixNano": str(s), "endTimeUnixNano": str(e),
                      "attributes": common + attrs})
    return {"resourceSpans": [{
        "resource": {"attributes": [_attr("service.name", "grid-agent")]},
        "scopeSpans": [{"scope": {"name": "temperature_modeling.agent"}, "spans": spans}],
    }]}


def send_langfuse(record: dict, post=None) -> None:
    if not langfuse_enabled():
        return
    host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    body = build_otlp(record)
    headers = {
        "Authorization": f"Bearer {os.environ['LANGFUSE_SECRET_KEY']}",
        "langfuse-project-id": os.environ["LANGFUSE_PROJECT_ID"],
        "x-langfuse-ingestion-version": "4",
        "Content-Type": "application/json",
    }
    post = post or requests.post

    def go():
        try:
            r = post(f"{host}/api/public/otel/v1/traces", json=body, headers=headers, timeout=5)
            if getattr(r, "status_code", 200) >= 300:
                log.warning("langfuse returned %s", r.status_code)
        except Exception as exc:
            log.warning("langfuse export failed: %s", exc)

    threading.Thread(target=go, daemon=True).start()
