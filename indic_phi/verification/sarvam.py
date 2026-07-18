"""Sarvam AI verification (language ID / transliteration) — optional API layer.

Used when SARVAM_API_KEY is set; the pipeline treats it as an additional gate on
top of the deterministic script check. Falls back to skip (with a flag in the
record's scores) when unavailable, so offline runs still complete.
"""

from __future__ import annotations

import logging
import os

import urllib.request
import json

log = logging.getLogger(__name__)

_LID_URL = "https://api.sarvam.ai/text-lid"

# Sarvam language codes for our language keys (extend at scale-out)
_SARVAM_CODES = {
    "hi": "hi-IN", "ta": "ta-IN", "bn": "bn-IN", "mr": "mr-IN", "te": "te-IN",
    "gu": "gu-IN", "kn": "kn-IN", "ml": "ml-IN", "pa": "pa-IN", "or": "od-IN",
    "ur": "ur-IN", "as": "as-IN",
}


def available() -> bool:
    return bool(os.environ.get("SARVAM_API_KEY"))


def identify_language(text: str) -> str | None:
    """Return Sarvam's language code for `text`, or None on failure/unavailable."""
    if not available():
        return None
    req = urllib.request.Request(
        _LID_URL,
        data=json.dumps({"input": text[:1000]}).encode(),
        headers={
            "api-subscription-key": os.environ["SARVAM_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read())
        return payload.get("language_code")
    except Exception as exc:
        log.warning("sarvam LID failed: %s", exc)
        return None


def check_language(text: str, language: str) -> dict:
    """Language-ID gate result.

    {'checked', 'passed', 'detected', 'confusable'} — a language's
    `lid_accept` list (configs/languages.yaml) names same-script codes the
    detector demonstrably confuses on form-style documents (hi <-> mr in
    Devanagari); those pass here but are flagged `confusable` so the caller
    can demand a compensating judge score."""
    from .. import config

    expected = _SARVAM_CODES.get(language)
    if expected is None or not available():
        return {"checked": False, "passed": True, "detected": None,
                "confusable": False}
    detected = identify_language(text)
    if detected is None:
        return {"checked": False, "passed": True, "detected": None,
                "confusable": False}
    accept = {expected} | set(config.languages()[language].get("lid_accept", []))
    return {"checked": True, "passed": detected in accept, "detected": detected,
            "confusable": detected != expected and detected in accept}
