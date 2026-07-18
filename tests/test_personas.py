import random

import pytest

from indic_phi import config
from indic_phi.identifiers.registry import GENERATORS
from indic_phi.personas import available_languages, sample_personas
from indic_phi.personas.wordlist_check import validate_wordlist
from indic_phi.substitution import substitute

# every shipped wordlist gets the full battery — new languages join automatically
SLICE_LANGS = available_languages()


def test_wordlists_exist_for_enabled_languages():
    enabled = set(config.languages(enabled_only=True))
    assert enabled <= set(available_languages())


@pytest.mark.parametrize("lang", available_languages())
def test_wordlist_valid(lang):
    from indic_phi.personas.sampler import wordlist
    assert validate_wordlist(wordlist(lang), lang) == []


@pytest.mark.parametrize("lang", SLICE_LANGS)
def test_sampler_produces_complete_personas(lang):
    script = config.languages()[lang]["script"]
    personas = sample_personas(lang, script, 25, seed=42)
    assert len({p.id for p in personas}) == 25
    for p in personas:
        assert p.name_native and p.name_roman and p.surname_roman
        assert len(p.pin) == 6 and p.pin.isdigit()
        assert 1 <= p.age <= 90
        assert p.gender in "MF"
        for key in ("gender_native", "address_native", "hospital_name", "physician_name"):
            assert p.extra.get(key), f"{lang}: missing extra[{key}]"


@pytest.mark.parametrize("lang", SLICE_LANGS)
def test_all_categories_generate_for_every_slice_language(lang):
    """Every taxonomy category must produce a valid value from a sampled persona."""
    script = config.languages()[lang]["script"]
    persona = sample_personas(lang, script, 1, seed=7)[0]
    text = " ".join("{{%s}}" % c for c in sorted(GENERATORS))
    result = substitute(text, persona, set(GENERATORS), random.Random(11))
    assert len(result.entities) == len(GENERATORS)
    assert not result.unknown_placeholders


def test_sampler_deterministic():
    a = sample_personas("hi", "Deva", 5, seed=42)
    b = sample_personas("hi", "Deva", 5, seed=42)
    assert [p.name_native for p in a] == [p.name_native for p in b]
    c = sample_personas("hi", "Deva", 5, seed=43)
    assert [p.name_native for p in a] != [p.name_native for p in c]


def test_pin_matches_district_prefix():
    personas = sample_personas("ta", "Taml", 30, seed=1)
    from indic_phi.personas import wordlist
    wl = wordlist("ta")
    prefixes = {d[1] for s in wl["states"].values() for d in s["districts"]}
    for p in personas:
        assert p.pin[:3] in prefixes
