"""Deterministic validation for persona wordlists (hand-written or
LLM-factory-generated). A wordlist that passes here yields personas whose
identifiers stay format-valid: PIN prefixes sit inside the state's real postal
zone, native strings are in the declared script, and every schema key the
sampler touches is present with enough variety."""

from __future__ import annotations

import functools

import yaml

from .. import config
from ..verification.script_check import _classify

# key -> minimum entries; [native, roman] pair lists are marked below
_MIN_COUNTS = {
    "given_m": 10, "given_f": 8, "surnames": 8, "occupations": 8,
    "religions": 3, "house_prefixes": 2, "localities": 6, "villages": 6,
    "hospital_patterns": 3, "employers": 4,
}
_PAIR_KEYS = {"given_m", "given_f", "surnames"}
_SCALAR_KEYS = {"language_native", "physician_prefix"}
_RELATION_KEYS = {"father", "husband", "mother", "wife", "son"}


@functools.lru_cache(maxsize=1)
def _pin_ranges() -> dict[str, list[str]]:
    path = config.CONFIG_DIR / "pin_ranges.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["pin_ranges"]


def _native_ok(text: str, script: str) -> bool:
    """Alphabetic chars must be the declared script (Latin always tolerated —
    matches the document gate; Latn wordlists are all-Latin by construction)."""
    letters = [b for ch in text if (b := _classify(ch))]
    if not letters:
        return False
    if script == "Latn":
        return all(b == "Latn" for b in letters)
    return all(b in (script, "Latn") for b in letters) \
        and any(b == script for b in letters)


def validate_wordlist(data: dict, language: str) -> list[str]:
    """Return a list of problems (empty = valid)."""
    lang_cfg = config.languages()[language]
    script = lang_cfg["script"]
    errors: list[str] = []

    for key in _SCALAR_KEYS:
        if not isinstance(data.get(key), str) or not data[key].strip():
            errors.append(f"{key}: missing or empty")

    for key, minimum in _MIN_COUNTS.items():
        values = data.get(key)
        if not isinstance(values, list) or len(values) < minimum:
            errors.append(f"{key}: need >= {minimum} entries, got "
                          f"{len(values) if isinstance(values, list) else 'none'}")
            continue
        if key in _PAIR_KEYS:
            for pair in values:
                if (not isinstance(pair, list) or len(pair) != 2
                        or not _native_ok(pair[0], script)):
                    errors.append(f"{key}: bad [native, roman] pair {pair!r}")
                    break
                if not pair[1].isascii():
                    errors.append(f"{key}: roman half not ASCII in {pair!r}")
                    break
        elif key == "hospital_patterns":
            for p in values:
                if "{district}" not in p:
                    errors.append(f"hospital_patterns: missing {{district}} in {p!r}")
                    break
        else:
            bad = [v for v in values if not isinstance(v, str)
                   or not _native_ok(v, script)]
            if bad and key not in ("employers",):  # employers may embed {district}
                errors.append(f"{key}: {len(bad)} entries not in {script} "
                              f"(e.g. {bad[0]!r})")

    relations = data.get("relations") or {}
    if not _RELATION_KEYS <= set(relations):
        errors.append(f"relations: need keys {sorted(_RELATION_KEYS)}")
    gender = data.get("gender") or {}
    if not {"M", "F"} <= set(gender):
        errors.append("gender: need M and F labels")

    states = data.get("states") or {}
    allowed = set(lang_cfg["states"])
    ranges = _pin_ranges()
    if not states:
        errors.append("states: empty")
    for code, state in states.items():
        if code not in allowed:
            errors.append(f"states: {code} not in languages.yaml states {sorted(allowed)}")
            continue
        districts = state.get("districts") or []
        if len(districts) < 4:
            errors.append(f"states.{code}: need >= 4 districts, got {len(districts)}")
        for entry in districts:
            if not (isinstance(entry, list) and len(entry) == 2
                    and isinstance(entry[1], str) and len(entry[1]) == 3
                    and entry[1].isdigit()):
                errors.append(f"states.{code}: bad district entry {entry!r}")
                break
            if entry[1][:2] not in ranges.get(code, []):
                errors.append(f"states.{code}: PIN prefix {entry[1]} outside "
                              f"postal zone {ranges.get(code)} for {code}")
                break
        if not state.get("native"):
            errors.append(f"states.{code}: missing native state name")
    return errors
