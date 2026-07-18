"""Single-record generation: prompt -> LLM -> placeholder validation -> substitution."""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass

from .. import config
from ..schema import Persona, Record
from ..substitution import PLACEHOLDER_RE, find_unknown_placeholders, substitute
from ..verification import generation_mode
from .client import ChatClient
from .prompts import (
    PROMPT_VERSION, build_generator_messages, choose_domain, choose_placeholders,
)

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3

_FENCE_RE = re.compile(r"^```[a-z]*\n|\n?```$", re.MULTILINE)


@dataclass
class GenerationStats:
    attempts: int = 0
    rejected_missing: int = 0
    rejected_unknown: int = 0
    failed: int = 0


def _validate_placeholders(text: str, required: list[str], known: set[str]) -> str | None:
    """Return a rejection reason, or None if the document is acceptable."""
    present = {m.group(1) for m in PLACEHOLDER_RE.finditer(text)}
    missing = [p for p in required if p not in present]
    if missing:
        return f"missing required placeholders: {', '.join('{{%s}}' % m for m in missing)}"
    unknown = find_unknown_placeholders(text, known)
    if unknown:
        return f"unknown/malformed placeholders: {', '.join(unknown[:5])}"
    return None


def process_document(
    persona: Persona,
    doc_type: str,
    text: str,
    record_id: str,
    rng: random.Random,
    provenance: set[str] | None = None,
    generation: dict | None = None,
) -> tuple[Record | None, str | None]:
    """Post-LLM half of the pipeline: validate placeholders, substitute, build Record.

    Shared by the live generation loop and the Data Designer path (which brings
    its own pre-generated documents). Returns (record, None) on success or
    (None, rejection_reason) — the reason doubles as retry feedback.
    """
    known = set(config.taxonomy())
    lang_cfg = config.languages()[persona.language]
    required = list(config.doc_types()[doc_type]["required"])
    text = _FENCE_RE.sub("", text).strip()

    reason = _validate_placeholders(text, required, known)
    if reason:
        return None, reason

    sub = substitute(text, persona, known, rng, provenance=provenance)
    record = Record(
        id=record_id,
        language=persona.language,
        script=lang_cfg["script"],
        tier=lang_cfg["tier"],
        doc_type=doc_type,
        persona_id=persona.id,
        text=sub.text,
        entities=sub.entities,
        code_switch_profile=persona.language if lang_cfg["tier"] == 4 else None,
        generation={
            **(generation or {}),
            "prompt_version": PROMPT_VERSION,
            "generation_mode": generation_mode(persona.language),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    errors = record.validate_spans()
    residual = [e for e in errors if "residual placeholder" in e]
    if residual and len(residual) == len(errors):
        # generator emitted brace junk that neither pre-substitution check
        # could see (single braces, native-script placeholder names, …) —
        # a model-output defect, so reject like the others
        return None, ("output contained stray '{' / '}' braces; use only the "
                      "listed {{PLACEHOLDER}} tokens and no other braces")
    if errors:  # offset mismatch: impossible by construction — hard bug signal
        raise AssertionError(f"span invariant violated for {record_id}: {errors}")
    return record, None


def generate_record(
    persona: Persona,
    doc_type: str,
    client: ChatClient,
    rng: random.Random,
    record_id: str,
    provenance: set[str] | None = None,
    stats: GenerationStats | None = None,
    placeholders: list[str] | None = None,
) -> Record | None:
    """Generate one span-annotated record; None if all attempts were rejected.

    `placeholders` may be pre-chosen by the caller (coverage-steered batch
    plans); otherwise sampled here."""
    stats = stats if stats is not None else GenerationStats()
    if placeholders is None:
        placeholders = choose_placeholders(doc_type, rng)
    domain, scenario = choose_domain(rng)  # fixed across retries

    feedback = None
    for _ in range(MAX_ATTEMPTS):
        stats.attempts += 1
        messages = build_generator_messages(persona, doc_type, placeholders, rng,
                                            feedback, scenario=scenario)
        result = client.complete(messages)

        record, reason = process_document(
            persona, doc_type, result.text, record_id, rng,
            provenance=provenance,
            generation={"backend": result.backend, "model": result.model,
                        "domain": domain},
        )
        if record is not None:
            return record
        if "missing" in reason:
            stats.rejected_missing += 1
        else:
            stats.rejected_unknown += 1
        feedback = reason
        log.debug("rejected %s (%s): %s", record_id, doc_type, reason)

    stats.failed += 1
    return None
