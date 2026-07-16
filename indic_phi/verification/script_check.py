"""Deterministic script-consistency verification (first, free quality gate).

For monolingual records: the dominant Indic script must match the language's
declared script. For code-switched (tier 4) records: predominantly Latin.
Latin letters are always tolerated in Indic documents (drug names, units, IDs).
"""

from __future__ import annotations

from dataclasses import dataclass

_SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "Deva": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Beng": [(0x0980, 0x09FF)],
    "Guru": [(0x0A00, 0x0A7F)],
    "Gujr": [(0x0A80, 0x0AFF)],
    "Orya": [(0x0B00, 0x0B7F)],
    "Taml": [(0x0B80, 0x0BFF)],
    "Telu": [(0x0C00, 0x0C7F)],
    "Knda": [(0x0C80, 0x0CFF)],
    "Mlym": [(0x0D00, 0x0D7F)],
    "Arab": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF)],
    "Mtei": [(0xABC0, 0xABFF), (0xAAE0, 0xAAFF)],
    "Olck": [(0x1C50, 0x1C7F)],
}

MIN_EXPECTED_LETTERS = 15      # doc must contain real content in its script
INDIC_PURITY_THRESHOLD = 0.995  # expected script / all Indic letters
FOREIGN_INDIC_TOLERANCE = 2    # short docs: absolute char allowance instead
LATIN_DOMINANCE_THRESHOLD = 0.70  # for code-switched docs


@dataclass
class ScriptCheckResult:
    passed: bool
    reason: str
    expected_fraction: float


def _classify(ch: str) -> str | None:
    """Script bucket for a letter: 'Latn', a known Indic script, or 'other'."""
    if not ch.isalpha():
        return None
    cp = ord(ch)
    if cp < 0x0250:
        return "Latn"
    for script, ranges in _SCRIPT_RANGES.items():
        if any(lo <= cp <= hi for lo, hi in ranges):
            return script
    return "other"


def check_script(text: str, expected_script: str) -> ScriptCheckResult:
    counts: dict[str, int] = {}
    for ch in text:
        bucket = _classify(ch)
        if bucket:
            counts[bucket] = counts.get(bucket, 0) + 1

    total_letters = sum(counts.values())
    if total_letters == 0:
        return ScriptCheckResult(False, "no letters in document", 0.0)

    if expected_script == "Latn":
        frac = counts.get("Latn", 0) / total_letters
        if frac < LATIN_DOMINANCE_THRESHOLD:
            return ScriptCheckResult(
                False, f"latin fraction {frac:.2f} < {LATIN_DOMINANCE_THRESHOLD}", frac)
        return ScriptCheckResult(True, "ok", frac)

    expected = counts.get(expected_script, 0)
    indic_total = sum(v for k, v in counts.items() if k not in ("Latn",))
    if expected < MIN_EXPECTED_LETTERS:
        return ScriptCheckResult(
            False, f"only {expected} {expected_script} letters (<{MIN_EXPECTED_LETTERS})",
            0.0)
    purity = expected / indic_total if indic_total else 0.0
    foreign = indic_total - expected
    if purity < INDIC_PURITY_THRESHOLD and foreign > FOREIGN_INDIC_TOLERANCE:
        return ScriptCheckResult(
            False, f"script purity {purity:.3f} < {INDIC_PURITY_THRESHOLD} "
                   f"({foreign} foreign-script letters)", purity)
    return ScriptCheckResult(True, "ok", purity)
