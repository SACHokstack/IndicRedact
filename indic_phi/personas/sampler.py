"""Persona sampler v0: programmatic, wordlist-driven, seeded.

Each persona carries everything its documents will substitute (names, address,
hospital "cast", native-language terms) so document generation stays consistent.
Wordlists live in indic_phi/personas/data/<lang>.json. The Census-grounded
alternative — demographics and narrative from nvidia/Nemotron-Personas-India,
identifiers still from here — lives in nemotron.py and feeds overrides through
sample_persona's keyword arguments.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

from ..identifiers import clinical
from ..schema import Persona

DATA_DIR = Path(__file__).resolve().parent / "data"

# roughly adult-skewed clinical population
_AGE_BANDS = [(0, 12, 0.10), (13, 25, 0.15), (26, 45, 0.35), (46, 65, 0.28), (66, 88, 0.12)]


@lru_cache(maxsize=None)
def wordlist(language: str) -> dict:
    path = DATA_DIR / f"{language}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no persona wordlist for language {language!r} — add {path.name} to enable it"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def available_languages() -> list[str]:
    return sorted(p.stem for p in DATA_DIR.glob("*.json"))


def _sample_age(rng: random.Random) -> int:
    lo, hi, _ = rng.choices(_AGE_BANDS, weights=[b[2] for b in _AGE_BANDS])[0]
    return rng.randint(lo, hi)


def sample_persona(
    language: str,
    script: str,
    rng: random.Random,
    index: int,
    *,
    state_code: str | None = None,
    gender: str | None = None,
    age: int | None = None,
    occupation: str | None = None,
) -> Persona:
    """Overrides (from an external persona source like Nemotron-Personas-India)
    are applied before dependent fields, so DOB matches age and the relative's
    relation matches age/gender."""
    wl = wordlist(language)

    gender = gender or rng.choice("MF")
    given_native, given_roman = rng.choice(wl["given_m" if gender == "M" else "given_f"])
    surname_native, surname_roman = rng.choice(wl["surnames"])

    if state_code is None or state_code not in wl["states"]:
        state_code = rng.choice(list(wl["states"]))
    state = wl["states"][state_code]
    district_native, pin_prefix = rng.choice(state["districts"])
    pin = pin_prefix + f"{rng.randint(0, 999):03d}"

    age = age if age is not None else max(1, _sample_age(rng))
    # relative: father for minors/young adults; spouse otherwise (opposite-gender lists)
    if age < 26 or rng.random() < 0.4:
        relation_key = "father"
        rel_given, _ = rng.choice(wl["given_m"])
    else:
        relation_key = "husband" if gender == "F" else "wife"
        rel_given, _ = rng.choice(wl["given_m" if gender == "F" else "given_f"])
    relative_name = f"{rel_given} {surname_native}"

    # physician + hospital "cast" for this persona's documents
    doc_given, _ = rng.choice(wl["given_m"] + wl["given_f"])
    doc_surname, _ = rng.choice(wl["surnames"])
    physician = f"{wl['physician_prefix']} {doc_given} {doc_surname}"
    hospital = rng.choice(wl["hospital_patterns"]).format(district=district_native)
    # ASHA workers are women drawn from the same name pools
    asha_given, _ = rng.choice(wl["given_f"])
    asha_worker = f"{asha_given} {rng.choice(wl['surnames'])[0]}"
    village = rng.choice(wl.get("villages") or wl["localities"])

    address = (f"{rng.choice(wl['house_prefixes'])} {rng.randint(1, 250)}, "
               f"{rng.choice(wl['localities'])}")
    birth_district = rng.choice(state["districts"])[0]

    return Persona(
        id=f"{language}-{index:05d}",
        language=language,
        script=script,
        state=state["native"],
        state_code=state_code,
        district=district_native,
        pin=pin,
        gender=gender,
        age=age,
        dob=clinical.generate_dob(rng, age),
        name_native=f"{given_native} {surname_native}",
        name_roman=f"{given_roman} {surname_roman}",
        surname_roman=surname_roman,
        relative_name=relative_name,
        relative_relation=wl["relations"][relation_key],
        occupation=occupation or rng.choice(wl["occupations"]),
        religion=rng.choice(wl["religions"]),
        extra={
            "gender_native": wl["gender"][gender],
            "address_native": address,
            "place_of_birth": birth_district,
            "employer": rng.choice(wl["employers"]).format(district=district_native),
            "language_native": wl["language_native"],
            "hospital_name": hospital,
            "physician_name": physician,
            "asha_worker_name": asha_worker,
            "village": village,
        },
    )


def sample_personas(language: str, script: str, n: int, seed: int) -> list[Persona]:
    rng = random.Random(f"{seed}:{language}")
    return [sample_persona(language, script, rng, i) for i in range(n)]
