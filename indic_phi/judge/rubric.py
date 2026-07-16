"""LLM-as-judge rubric scoring ( stage 4).

Four axes, 1-5 each: clinical plausibility, format validity, language quality,
DPDP category accuracy. The judge sees the document with its entity annotations
inlined so it can score span/category correctness, not just fluency.
"""

from __future__ import annotations

import json
import logging
import re

from ..generation.client import ChatClient
from ..schema import Record

log = logging.getLogger(__name__)

JUDGE_VERSION = "judge-v1"
MIN_OVERALL = 3.5  # records below this are filtered out

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

AXES = ["clinical_plausibility", "format_validity", "language_quality",
        "dpdp_category_accuracy"]


def _annotated_view(record: Record, max_chars: int = 4000) -> str:
    """Document with inline [LABEL: value] markers for the judge."""
    parts, cursor = [], 0
    for e in sorted(record.entities, key=lambda e: e.start):
        parts.append(record.text[cursor:e.start])
        parts.append(f"[{e.label}: {e.value}]")
        cursor = e.end
    parts.append(record.text[cursor:])
    return "".join(parts)[:max_chars]


def build_judge_messages(record: Record) -> list[dict]:
    system = (
        "You are a strict quality judge for synthetic Indian clinical documents used to train "
        "PII de-identification models. Score the document on four axes, each an integer 1-5:\n"
        "- clinical_plausibility: is this medically coherent for the stated document type?\n"
        "- format_validity: do the [ANNOTATED: values] look format-correct for their Indian "
        "identifier type (Aadhaar grouping, +91 mobiles, PIN codes, dates)?\n"
        "- language_quality: is the target-language text natural, correct clinical register "
        "(for code-switched documents: realistic Indian clinical code-switching)?\n"
        "- dpdp_category_accuracy: is every annotated span truly the PII category it claims, "
        "and is no obvious personal data left unannotated?\n"
        'Respond with ONLY JSON: {"clinical_plausibility": n, "format_validity": n, '
        '"language_quality": n, "dpdp_category_accuracy": n, "overall": x.x, "rationale": "..."}'
    )
    user = (
        f"Document type: {record.doc_type}. Language: {record.language} "
        f"(script {record.script}).\n\n{_annotated_view(record)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_judge_response(text: str) -> dict | None:
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        scores = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not all(isinstance(scores.get(a), (int, float)) for a in AXES):
        return None
    if "overall" not in scores:
        scores["overall"] = sum(scores[a] for a in AXES) / len(AXES)
    return scores


def score_record(record: Record, client: ChatClient) -> dict:
    """Score and stamp record.scores['judge']; unparseable => overall 0 (filtered)."""
    result = client.complete(build_judge_messages(record), json_mode=True)
    scores = parse_judge_response(result.text)
    if scores is None:
        log.warning("unparseable judge response for %s", record.id)
        scores = {a: 0 for a in AXES} | {"overall": 0.0, "rationale": "unparseable"}
    scores["judge_version"] = JUDGE_VERSION
    scores["judge_model"] = f"{result.backend}/{result.model}"
    record.scores["judge"] = scores
    return scores
