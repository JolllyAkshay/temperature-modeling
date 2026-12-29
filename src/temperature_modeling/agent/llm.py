"""
The model client, and the answer used when there's no model to call.

The plan runs on Groq's free tier (openai/gpt-oss-120b): about 10 requests
and 8,000 tokens a minute, 100 requests and 200,000 tokens a day for the
whole account. The client keeps requests small and reports token use so the
limits in limits.py can hold the line.

Switching to another provider later means another class with the same
complete() method; loop.py doesn't change.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import List, Optional

log = logging.getLogger(__name__)

DEFAULT_MODEL = "openai/gpt-oss-120b"


class ModelUnavailable(RuntimeError):
    """No key, a rate limit, or the provider failed; the loop falls back."""


class GroqChat:
    name = "groq"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 timeout: float = 30.0):
        self.model = model or os.environ.get("AGENT_MODEL") or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.timeout = timeout
        self._client = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get(self):
        if self._client is None:
            if not self.api_key:
                raise ModelUnavailable("GROQ_API_KEY is not set")
            from groq import Groq
            self._client = Groq(api_key=self.api_key, timeout=self.timeout, max_retries=0)
        return self._client

    def complete(self, messages: List[dict], tools: Optional[list] = None,
                 tool_choice: str = "auto", max_tokens: int = 700) -> dict:
        """One chat call. Returns {"content", "tool_calls": [{"id", "name",
        "arguments"}], "usage": {"input_tokens", "output_tokens"}, "ms",
        "assistant_message"} where assistant_message goes back into the
        history as is."""
        client = self._get()
        kwargs = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                      temperature=0.2)
        if tools:
            kwargs.update(tools=tools, tool_choice=tool_choice)
        t0 = time.time()
        try:
            try:
                resp = client.chat.completions.create(reasoning_effort="low", **kwargs)
            except TypeError:
                # An older groq package without reasoning_effort.
                resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            raise ModelUnavailable(f"{type(exc).__name__}" + (f" {status}" if status else "")) from exc
        msg = resp.choices[0].message
        calls = []
        for tc in (msg.tool_calls or []):
            calls.append({"id": tc.id, "name": tc.function.name,
                          "arguments": tc.function.arguments or "{}"})
        usage = getattr(resp, "usage", None)
        assistant = {"role": "assistant", "content": msg.content or ""}
        if calls:
            assistant["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        return {
            "content": (msg.content or "").strip(),
            "tool_calls": calls,
            "usage": {"input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                      "output_tokens": getattr(usage, "completion_tokens", 0) or 0},
            "ms": int((time.time() - t0) * 1000),
            "assistant_message": assistant,
        }


def parse_args(raw: str) -> dict:
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        return {}
