"""Census-grounded personas from nvidia/Nemotron-Personas-India (HF, CC BY 4.0).

The dataset supplies the demographic backbone — age, sex, marital status,
education, occupation, urban/rural zone, state/district (Census-calibrated,
36 states / 634 districts) — plus a narrative persona used to ground document
tone. Everything identifier-bearing (native-script names, district+PIN chain,
DOB, relatives, hospital cast) still comes from our deterministic sampler, so
spans and format validity are untouched.

Rows are fetched server-side-filtered through the HF datasets-server API (no
multi-GB split downloads) and cached under data/personas/nemotron/, then
sampled deterministically by seed:

    uv run python -m indic_phi.personas.nemotron --languages hi ta or hinglish
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

from ..schema import Persona
from .sampler import sample_persona, wordlist

API = "https://datasets-server.huggingface.co/filter"
DATASET = "nvidia/Nemotron-Personas-India"
CACHE_DIR = Path("data/personas/nemotron")

# language -> (split, first_language filter). hi uses the Devanagari split
# (ALL its fields are Devanagari, filter value included) so narrative +
# occupation are native-script; hinglish uses the romanized-Hindi split;
# ta/or personas exist only in the English split, filtered by mother tongue.
LANG_SOURCES = {
    "hi": ("hi_Deva_IN", "हिंदी"),
    "hinglish": ("hi_Latn_IN", "Hindi"),
    "ta": ("en_IN", "Tamil"),
    "or": ("en_IN", "Odia"),
}

# Nemotron state names -> our wordlist state codes (only states we cover;
# the hi_Deva split localizes state names, so both spellings are listed)
STATE_TO_CODE = {
    "Uttar Pradesh": "UP", "Madhya Pradesh": "MP", "Bihar": "BR",
    "Rajasthan": "RJ", "Delhi": "DL", "Tamil Nadu": "TN", "Puducherry": "PY",
    "Odisha": "OD", "Maharashtra": "MH", "Haryana": "HR",
    "उत्तर प्रदेश": "UP", "मध्य प्रदेश": "MP", "बिहार": "BR",
    "राजस्थान": "RJ", "दिल्ली": "DL",
}

# sex field is localized per split: English / Devanagari / romanized Hindi
SEX_TO_GENDER = {"Male": "M", "Female": "F", "पुरुष": "M", "महिला": "F",
                 "Purush": "M", "Mahila": "F"}

KEEP_FIELDS = ["uuid", "persona", "sex", "age", "marital_status",
               "education_level", "occupation", "first_language", "zone",
               "state", "district"]

_PAGE = 100


def _api_page(split: str, where: str, offset: int, length: int) -> dict:
    params = urllib.parse.urlencode({
        "dataset": DATASET, "config": "default", "split": split,
        "where": where, "offset": offset, "length": length,
    })
    data: dict = {}
    for attempt in range(10):
        try:
            with urllib.request.urlopen(f"{API}?{params}", timeout=60) as resp:
                data = json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError) as exc:
            data = {"error": str(exc)}
        if "rows" in data:
            return data
        # index still building / transient duckdb or 5xx errors — poll
        time.sleep(20 + 10 * attempt)
    raise RuntimeError(f"datasets-server filter failed for {split}: {data}")


def fetch_rows(language: str, n: int, cache_dir: Path = CACHE_DIR) -> Path:
    """Fetch n filtered rows for a language and cache them as JSONL."""
    split, first_language = LANG_SOURCES[language]
    where = f"\"first_language\"='{first_language}'"
    rows: list[dict] = []
    offset = 0
    while len(rows) < n:
        page = _api_page(split, where, offset, min(_PAGE, n - len(rows)))
        batch = [r["row"] for r in page["rows"]]
        if not batch:
            break
        rows.extend({k: r.get(k) for k in KEEP_FIELDS} for r in batch)
        offset += len(batch)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{language}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_rows(language: str, cache_dir: Path = CACHE_DIR) -> list[dict]:
    path = cache_dir / f"{language}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"no cached Nemotron personas for {language!r} — run: "
            f"uv run python -m indic_phi.personas.nemotron --languages {language}"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _context_from(row: dict) -> str:
    """Narrative grounding with the synthetic name stripped so it can never
    leak into a document as an unannotated name. Narratives open either with
    the name ("Sek Bag is a ledger clerk...") or, in the Hindi splits, with an
    age clause before it ("40 की उम्र में, पूजा देवी शान्त..."), so a leading
    digit-bearing clause is removed first, then the two name tokens."""
    text = (row.get("persona") or "").strip()
    head, _, rest = text.partition(",")
    if any(c.isdigit() for c in head) and rest:
        text = rest.strip()
    words = text.split()
    text = " ".join(words[2:]) if len(words) > 4 else " ".join(words)
    if len(text) > 320:
        cut = max(text.rfind("। ", 0, 320), text.rfind(". ", 0, 320))
        text = text[: cut + 1] if cut > 40 else text[:320]
    return text


# census category-label noise that is not a document-plausible value
_OCC_NOISE_SUFFIXES = (", अन्य", ", Other", ", Anya", ", others", ", Others")


def _occupation_override(occupation: str | None) -> str | None:
    """Nemotron's occupation is used for every language so document and
    narrative agree (the script gate tolerates Latin in native-script docs,
    matching how Indian clinical records really mix English). Composite
    category labels ("Koi Naukri Nahin / Sevanivrut") are not document-
    plausible values and fall back to the wordlist occupation."""
    if not occupation or "/" in occupation:
        return None
    for suffix in _OCC_NOISE_SUFFIXES:
        occupation = occupation.removesuffix(suffix)
    return occupation.strip()


def sample_nemotron_personas(
    language: str, script: str, n: int, seed: int,
    rows: list[dict] | None = None, cache_dir: Path = CACHE_DIR,
) -> list[Persona]:
    """Deterministic: same cached rows + seed -> same personas."""
    wordlist(language)  # fail early if the language has no wordlist
    rows = rows if rows is not None else load_rows(language, cache_dir)
    if not rows:
        raise ValueError(f"empty Nemotron persona cache for {language!r}")
    rng = random.Random(f"{seed}:{language}:nemotron")
    picked = [rows[i % len(rows)] for i in range(n)] if n > len(rows) \
        else rng.sample(rows, n)
    personas = []
    for i, row in enumerate(picked):
        persona = sample_persona(
            language, script, rng, i,
            state_code=STATE_TO_CODE.get(row.get("state") or ""),
            gender=SEX_TO_GENDER.get(row.get("sex") or ""),
            age=min(int(row["age"]), 95) if row.get("age") else None,
            occupation=_occupation_override(row.get("occupation")),
        )
        persona.extra["persona_context"] = _context_from(row)
        persona.extra["nemotron"] = {
            "uuid": row.get("uuid"),
            "marital_status": row.get("marital_status"),
            "education_level": row.get("education_level"),
            "zone": row.get("zone"),
            "state": row.get("state"),
            "district": row.get("district"),
            "occupation": row.get("occupation"),
        }
        personas.append(persona)
    return personas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="*", default=list(LANG_SOURCES))
    parser.add_argument("--per-lang", type=int, default=200)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()
    for lang in args.languages:
        path = fetch_rows(lang, args.per_lang, args.cache_dir)
        print(f"{lang}: cached {sum(1 for _ in open(path, encoding='utf-8'))} rows -> {path}")
