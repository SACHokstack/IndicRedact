"""Placeholder -> value substitution with exact span tracking.

The LLM generates documents containing typed placeholders:
    {{PATIENT_NAME}}   — repeated occurrences get the SAME value
    {{RELATIVE_NAME_2}} — numeric suffix requests a distinct instance

Substitution walks the text left-to-right, injects deterministically generated
values, and records (start, end, label, value) spans in output coordinates.
Spans are exact by construction — no LLM offset arithmetic anywhere.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from ..identifiers import GenContext, generate_value
from ..schema import Entity, Persona

PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Z][A-Z0-9_]*?)(?:_(\d+))?\s*\}\}")
# catches malformed variants the strict regex would skip, e.g. {PATIENT_NAME} or {{name}}
SUSPECT_RE = re.compile(r"\{\{[^}]*\}\}|\{[A-Z_]{3,}\}")


@dataclass
class SubstitutionResult:
    text: str
    entities: list[Entity]
    values_used: dict[str, str] = field(default_factory=dict)  # instance key -> value
    unknown_placeholders: list[str] = field(default_factory=list)


def find_unknown_placeholders(text: str, known_categories: set[str]) -> list[str]:
    """Placeholder-looking tokens that are not valid categories (reject/retry signal)."""
    unknown = []
    for m in SUSPECT_RE.finditer(text):
        pm = PLACEHOLDER_RE.fullmatch(m.group(0))
        if pm is None or pm.group(1) not in known_categories:
            unknown.append(m.group(0))
    return unknown


def substitute(
    text: str,
    persona: Persona,
    known_categories: set[str],
    rng: random.Random,
    provenance: set[str] | None = None,
) -> SubstitutionResult:
    """Replace all placeholders, returning final text + exact entity spans.

    `provenance`, if given, collects every substituted value (leakage audit input).
    """
    ctx = GenContext(persona=persona, rng=rng)
    values: dict[str, str] = {}       # "CATEGORY" or "CATEGORY_2" -> stable value
    out_parts: list[str] = []
    entities: list[Entity] = []
    cursor = 0                        # position in input text
    out_len = 0                       # length of output so far

    for m in PLACEHOLDER_RE.finditer(text):
        category, instance = m.group(1), m.group(2)
        if category not in known_categories:
            continue  # left in place; caught by find_unknown_placeholders upstream
        key = f"{category}_{instance}" if instance else category

        chunk = text[cursor:m.start()]
        out_parts.append(chunk)
        out_len += len(chunk)

        if key not in values:
            values[key] = generate_value(category, ctx)
        value = values[key]

        out_parts.append(value)
        entities.append(Entity(start=out_len, end=out_len + len(value),
                               label=category, value=value))
        out_len += len(value)
        cursor = m.end()

    out_parts.append(text[cursor:])
    final_text = "".join(out_parts)

    if provenance is not None:
        provenance.update(values.values())

    return SubstitutionResult(
        text=final_text,
        entities=entities,
        values_used=values,
        unknown_placeholders=find_unknown_placeholders(final_text, known_categories),
    )
