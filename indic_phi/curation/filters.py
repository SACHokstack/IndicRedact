"""Heuristic record filters applied after verification, before the judge."""

from __future__ import annotations

import re

from ..schema import Record

MIN_CHARS = 80
MAX_CHARS = 6000
MIN_ENTITIES = 3

# Generator left its own filler instead of a typed placeholder, e.g.
# "[வீட்டு முகவரி]" / "[Auto-generated number]".
_BRACKET_FILLER = re.compile(r"\[[^\[\]\n]{2,60}\]")


def filter_reason(record: Record) -> str | None:
    """Return why the record should be dropped, or None to keep it."""
    n = len(record.text)
    if n < MIN_CHARS:
        return f"too short ({n} chars)"
    if n > MAX_CHARS:
        return f"too long ({n} chars)"
    if len(record.entities) < MIN_ENTITIES:
        return f"too few entities ({len(record.entities)})"
    if record.validate_spans():
        return "span invariant violated"
    for m in _BRACKET_FILLER.finditer(record.text):
        # brackets wrapping a substituted entity value are stylistic, not filler
        if not any(e.start < m.end() and m.start() < e.end for e in record.entities):
            return "bracket filler residue"
    # degenerate generation: one line repeated
    lines = [l.strip() for l in record.text.splitlines() if l.strip()]
    if len(lines) >= 6 and len(set(lines)) <= len(lines) // 3:
        return "highly repetitive lines"
    return None
