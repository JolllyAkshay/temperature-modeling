"""
Checks around a question and its answer, in code rather than in the prompt.

  check_question   length and emptiness, before anything is spent
  ungrounded       numbers in the answer that no tool returned
"""

from __future__ import annotations

import json
import re
from typing import Iterable, List

MAX_QUESTION_CHARS = 500

_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def check_question(q: str) -> str:
    """The cleaned question, or raise ValueError with a reason for the user."""
    q = (q or "").strip()
    if not q:
        raise ValueError("Ask a question about grid load.")
    if len(q) > MAX_QUESTION_CHARS:
        raise ValueError(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    return q


def _numbers_in(obj) -> List[float]:
    text = json.dumps(obj) if not isinstance(obj, str) else obj
    text = _DATE.sub(" ", text)
    out = []
    for m in _NUM.finditer(text):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


def _is_calendar(answer: str, start: int, end: int, value: float) -> bool:
    """A day of the month next to a month name, or a year."""
    if value.is_integer() and 1990 <= value <= 2100:
        return True
    if value.is_integer() and 1 <= value <= 31:
        before = answer[max(0, start - 10):start].lower()
        after = answer[end:end + 6].lower()
        if any(m in before for m in _MONTHS) or any(m in after for m in _MONTHS):
            return True
    return False


def ungrounded(answer: str, tool_results: Iterable[dict]) -> List[str]:
    """Numbers in the answer that no tool result supports, allowing for
    rounding to whole numbers and for a sign dropped in words ("fell 2.1")."""
    known = set()
    for r in tool_results:
        for v in _numbers_in(r):
            for x in (v, abs(v)):
                known.update({round(x, 1), round(x), round(x, 2)})
    text = _DATE.sub(lambda m: " " * len(m.group()), answer or "")
    bad = []
    for m in _NUM.finditer(text):
        raw = m.group()
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        if _is_calendar(text, m.start(), m.end(), v):
            continue
        cands = {round(abs(v), 1), round(abs(v)), round(abs(v), 2)}
        # "7 grids", "3 tools" and other small counts are not data claims.
        if v.is_integer() and abs(v) <= 7:
            continue
        if not (cands & known):
            bad.append(raw)
    return bad
