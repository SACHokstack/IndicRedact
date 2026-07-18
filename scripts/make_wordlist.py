#!/usr/bin/env python3
"""Wordlist factory: LLM-drafted persona wordlists for new languages,
deterministically validated before they ship.

The LLM (free NVIDIA Build tier by default) gets an existing wordlist as a
one-shot schema example plus hard scaffolding for the target language — its
states and the postal-zone PIN prefixes each district must use — so it only
supplies culturally-correct native strings. validate_wordlist() gates the
output (script purity, PIN zones, schema completeness); failures are fed back
for up to 3 repair rounds. Always human-review the printed sample personas.

    uv run scripts/make_wordlist.py --languages bn mr te
    uv run scripts/make_wordlist.py --languages sat --model <route-model>
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_phi import config
from indic_phi.generation import ChatClient
from indic_phi.personas.sampler import DATA_DIR, sample_personas, wordlist
from indic_phi.personas.wordlist_check import _pin_ranges, validate_wordlist

log = logging.getLogger("make_wordlist")

EXAMPLE_LANG = "or"      # compact but complete schema example
MAX_ATTEMPTS = 3
DEFAULT_MODEL = "nvidia/llama-3.3-nemotron-super-49b-v1"


def _prompt(language: str) -> list[dict]:
    lang_cfg = config.languages()[language]
    ranges = _pin_ranges()
    scaffold = {code: ranges.get(code, []) for code in lang_cfg["states"]}
    example = json.dumps(wordlist(EXAMPLE_LANG), ensure_ascii=False, indent=1)

    system = (
        "You produce persona wordlists for synthetic Indian clinical documents. "
        "Output ONLY a JSON object, no commentary, matching the example schema "
        "exactly. All native-script strings must be culturally authentic for the "
        "target language and region; every [native, roman] pair needs an ASCII "
        "romanization."
    )
    user = (
        f"Example wordlist (language: {config.languages()[EXAMPLE_LANG]['name']}):\n"
        f"{example}\n\n"
        f"Now produce the same-schema wordlist for {lang_cfg['name']} "
        f"({lang_cfg['native']}), script {lang_cfg['script']}.\n"
        f"Requirements:\n"
        f"- given_m >= 12, given_f >= 10, surnames >= 10, occupations >= 10, "
        f"localities >= 8, villages >= 8, employers >= 5, hospital_patterns >= 3 "
        f"(each containing the literal placeholder {{district}}).\n"
        f"- states: exactly these state codes with REAL districts of that state: "
        f"{json.dumps(scaffold)}. Each state needs >= 5 districts as "
        f"[native_district_name, \"3-digit PIN prefix\"], and the first TWO "
        f"digits of every PIN prefix MUST come from that state's allowed list "
        f"shown above (third digit: the district's real PIN where known, else "
        f"any digit).\n"
        f"- relations: father/husband/mother/wife/son terms in {lang_cfg['name']}.\n"
        f"- gender: M and F labels in {lang_cfg['name']}.\n"
        f"- language_native: the language's own name in its script."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])


def make_wordlist(language: str, client: ChatClient, force: bool = False) -> bool:
    out = DATA_DIR / f"{language}.json"
    if out.exists() and not force:
        log.info("[%s] exists, skipping (--force to regenerate)", language)
        return True

    messages = _prompt(language)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        result = client.complete(messages, json_mode=True)
        try:
            data = _extract_json(result.text)
            errors = validate_wordlist(data, language)
        except (ValueError, json.JSONDecodeError) as exc:
            errors = [f"unparseable JSON: {exc}"]
        if not errors:
            out.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            log.info("[%s] valid on attempt %d -> %s", language, attempt, out)
            return True
        log.warning("[%s] attempt %d: %d problems (%s ...)", language, attempt,
                    len(errors), errors[0])
        messages.append({"role": "assistant", "content": result.text})
        messages.append({"role": "user", "content":
                         "Fix these problems and output the corrected full JSON "
                         "object only:\n- " + "\n- ".join(errors[:10])})
    log.error("[%s] failed after %d attempts", language, MAX_ATTEMPTS)
    return False


def review(language: str) -> None:
    """Print sample personas for the mandatory human read-through."""
    lang_cfg = config.languages()[language]
    wordlist.cache_clear()
    for p in sample_personas(language, lang_cfg["script"], 3, seed=7):
        print(f"  {p.name_native} ({p.name_roman}) | {p.gender}/{p.age} | "
              f"{p.district} {p.pin} | {p.occupation} | {p.extra['hospital_name']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="generator route model (default: free NVIDIA Build)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config.load_dotenv()

    client = ChatClient("generator", model=args.model)
    failed = []
    for lang in args.languages:
        if make_wordlist(lang, client, args.force):
            print(f"\n{lang}: sample personas (review names/districts!):")
            review(lang)
        else:
            failed.append(lang)
    if failed:
        log.error("needs manual attention: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
