"""Offline deterministic mock backend.

Lets the entire pipeline (generation -> substitution -> verification -> judge ->
curation -> export) run end-to-end with zero API keys: the generator mock builds
a placeholder document from the native-script context words and the placeholder
list found in the prompt; the judge mock returns rubric JSON.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter

_PLACEHOLDER_LINE = re.compile(r"\{\{[A-Z][A-Z0-9_]*\}\}")


def _native_tokens(prompt: str) -> list[str]:
    """Non-ASCII words from the prompt (persona context) — reused as filler
    text. Only the dominant Unicode block is kept so mock documents stay
    script-pure even when the prompt mixes scripts (e.g. the fixed आयु/age
    label, or English narrative grounding with typographic hyphens)."""
    tokens = re.findall(r"[^\x00-\x7F][^\s,.:;()|]*", prompt)
    tokens = [t for t in tokens if len(t) >= 2 and t[0].isalpha()]
    if not tokens:
        return ["synthetic", "clinical", "note"]
    block = lambda ch: unicodedata.name(ch, "?").split(" ")[0]
    dominant = Counter(block(t[0]) for t in tokens).most_common(1)[0][0]
    return [t for t in tokens if block(t[0]) == dominant]


def _generator_response(prompt: str) -> str:
    placeholders = list(dict.fromkeys(_PLACEHOLDER_LINE.findall(prompt)))
    rng = random.Random(hashlib.sha256(prompt.encode()).hexdigest())
    filler = _native_tokens(prompt)
    lines = []
    for ph in placeholders:
        words = rng.choices(filler, k=rng.randint(2, 5))
        lines.append(f"{' '.join(words)}: {ph}।")
    # repeat one placeholder to exercise same-value-on-repeat behaviour
    if placeholders:
        words = rng.choices(filler, k=3)
        lines.append(f"{' '.join(words)} {placeholders[0]} {' '.join(rng.choices(filler, k=2))}।")
    return "\n".join(lines)


def _judge_response() -> str:
    return json.dumps({
        "clinical_plausibility": 4,
        "format_validity": 5,
        "language_quality": 4,
        "dpdp_category_accuracy": 5,
        "overall": 4.5,
        "rationale": "mock verdict",
    })


def _refiner_response(prompt: str) -> str:
    """Digit-blind mock anonymizer: masks numeric/email PII, misses everything
    else (names, native-script values) — mimicking an English-centric detector
    so the GDR eval harness exercises both hit and miss paths offline."""
    marker = "Apply these instructions to this text:"
    text = prompt.split(marker, 1)[-1].strip() if marker in prompt else prompt
    text = re.sub(r"[0-9][0-9 ./-]{3,}[0-9]", lambda m: re.sub(r"[0-9]", "9", m.group()), text)
    return re.sub(r"\S+@\S+", lambda m: "x" * len(m.group()), text)


def respond(role: str, messages: list[dict]) -> str:
    prompt = "\n".join(m.get("content", "") for m in messages)
    if role == "judge":
        return _judge_response()
    if role == "enricher":
        return "synthetic persona context"
    if role == "refiner":
        return _refiner_response(prompt)
    return _generator_response(prompt)
