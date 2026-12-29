"""
Caps that keep the agent inside Groq's free tier for the whole account:
about 8,000 tokens and 10 requests a minute, 200,000 tokens and 100 requests
a day on openai/gpt-oss-120b (Groq's rate-limits page, read 2026-12-29).

  per visitor  AGENT_PER_VISITOR_DAY questions a day (default 3)
  per day      AGENT_PER_DAY questions in total (default 20)
  per minute   one question's worth of tokens: a question waits until the
               last minute's tokens leave room, or is turned away

When the model is turned away, the loop still answers from the tools
without it (fallback.py), so a capped visitor isn't left with nothing.
In memory only: a restart resets the counts, which errs toward answering.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from datetime import datetime, timezone


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class Limits:
    def __init__(self, per_visitor=None, per_day=None, tokens_per_minute=None,
                 clock=time.time):
        self.per_visitor = per_visitor if per_visitor is not None else _env_int("AGENT_PER_VISITOR_DAY", 3)
        self.per_day = per_day if per_day is not None else _env_int("AGENT_PER_DAY", 20)
        self.tpm = tokens_per_minute if tokens_per_minute is not None else _env_int("AGENT_TOKENS_PER_MINUTE", 7500)
        self.clock = clock
        self._lock = threading.Lock()
        self._day = None
        self._visitors = {}
        self._total = 0
        self._tokens = deque()   # (time, tokens)

    def _roll(self):
        day = datetime.fromtimestamp(self.clock(), tz=timezone.utc).date()
        if day != self._day:
            self._day, self._visitors, self._total = day, {}, 0

    def allow_model(self, visitor: str) -> tuple:
        """(True, "") to use the model for this question, else (False, why).
        Counts the question when it's allowed."""
        with self._lock:
            self._roll()
            if self._visitors.get(visitor, 0) >= self.per_visitor:
                return False, "visitor_limit"
            if self._total >= self.per_day:
                return False, "daily_limit"
            self._visitors[visitor] = self._visitors.get(visitor, 0) + 1
            self._total += 1
            return True, ""

    def tokens_last_minute(self) -> int:
        now = self.clock()
        while self._tokens and now - self._tokens[0][0] > 60:
            self._tokens.popleft()
        return sum(t for _, t in self._tokens)

    def wait_for_room(self, needed: int, max_wait: float = 20.0, sleep=time.sleep) -> bool:
        """Wait until the last minute's tokens plus `needed` fit; False if
        that takes longer than max_wait."""
        deadline = self.clock() + max_wait
        while True:
            with self._lock:
                if self.tokens_last_minute() + needed <= self.tpm:
                    return True
            if self.clock() >= deadline:
                return False
            sleep(1.0)

    def spend(self, tokens: int):
        with self._lock:
            self._tokens.append((self.clock(), int(tokens)))

    def status(self) -> dict:
        with self._lock:
            self._roll()
            return {"questions_today": self._total, "per_day": self.per_day,
                    "per_visitor": self.per_visitor,
                    "tokens_last_minute": self.tokens_last_minute()}
