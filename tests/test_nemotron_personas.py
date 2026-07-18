"""Nemotron-Personas-India persona source: demographic mapping, script policy
for occupation, name-stripped narrative grounding, determinism, prompt wiring.
All offline — rows are fabricated, never fetched."""

import random

from indic_phi.generation import generate_record, mock_client
from indic_phi.generation.prompts import build_generator_messages, choose_placeholders
from indic_phi.personas.nemotron import sample_nemotron_personas

ROW_OD = {
    "uuid": "abc123", "sex": "Male", "age": 34,
    "marital_status": "Currently Married", "education_level": "Graduate & above",
    "occupation": "Ledger Clerk", "first_language": "Odia", "zone": "Urban",
    "state": "Odisha", "district": "Jagatsinghapur",
    "persona": "Sek Bag is a detail-driven ledger clerk whose disciplined faith "
               "and practical curiosity combine into a methodical life.",
}
ROW_HING = {
    "uuid": "def456", "sex": "Female", "age": 29,
    "marital_status": "Never Married", "education_level": "Higher Secondary",
    "occupation": "Hair Stylist", "first_language": "Hindi", "zone": "Urban",
    "state": "Maharashtra", "district": "Pune",
    "persona": "Meena Devi is a hair stylist who runs a busy salon.",
}


def test_demographics_and_state_mapped():
    p = sample_nemotron_personas("or", "Orya", 1, seed=7, rows=[ROW_OD])[0]
    assert p.gender == "M"
    assert p.age == 34
    assert p.state_code == "OD"                 # Odisha -> our wordlist state
    assert p.pin.startswith("75")               # PIN still from our chain
    assert p.dob                                # DOB derived from Nemotron age
    assert p.extra["nemotron"]["uuid"] == "abc123"
    assert p.extra["nemotron"]["district"] == "Jagatsinghapur"


def test_occupation_policy():
    # Nemotron occupation is used for every language (keeps document and
    # narrative consistent); composite category labels fall back to wordlist
    p_or = sample_nemotron_personas("or", "Orya", 1, seed=7, rows=[ROW_OD])[0]
    assert p_or.occupation == "Ledger Clerk"
    unemployed = dict(ROW_OD, occupation="Koi Naukri Nahin / Sevanivrut")
    p_u = sample_nemotron_personas("or", "Orya", 1, seed=7, rows=[unemployed])[0]
    assert "/" not in p_u.occupation           # wordlist fallback
    noisy = dict(ROW_HING, occupation="School Inspector, Other")
    p_n = sample_nemotron_personas("hinglish", "Latn", 1, seed=7, rows=[noisy])[0]
    assert p_n.occupation == "School Inspector"


def test_narrative_context_strips_name():
    p = sample_nemotron_personas("or", "Orya", 1, seed=7, rows=[ROW_OD])[0]
    ctx = p.extra["persona_context"]
    assert "Sek" not in ctx and "Bag" not in ctx
    assert "ledger clerk" in ctx
    # Hindi-split template: age clause before the name
    hindi = dict(ROW_OD, persona="40 की उम्र में, पूजा देवी शान्त समस्या-समाधान "
                                 "शैली को लोक कला के प्रति प्रेम के साथ जोड़ती है।")
    p_hi = sample_nemotron_personas("or", "Orya", 1, seed=7, rows=[hindi])[0]
    ctx_hi = p_hi.extra["persona_context"]
    assert "पूजा" not in ctx_hi and "देवी" not in ctx_hi
    assert "समस्या" in ctx_hi


def test_deterministic_by_seed():
    a = sample_nemotron_personas("or", "Orya", 2, seed=9, rows=[ROW_OD, ROW_HING])
    b = sample_nemotron_personas("or", "Orya", 2, seed=9, rows=[ROW_OD, ROW_HING])
    assert [(p.id, p.name_native, p.pin, p.dob) for p in a] == \
           [(p.id, p.name_native, p.pin, p.dob) for p in b]


def test_prompt_carries_background_and_generation_passes():
    p = sample_nemotron_personas("or", "Orya", 1, seed=7, rows=[ROW_OD])[0]
    rng = random.Random(3)
    messages = build_generator_messages(
        p, "opd_prescription", choose_placeholders("opd_prescription", rng), rng)
    assert "Patient background" in messages[1]["content"]

    record = generate_record(p, "opd_prescription", mock_client("generator"),
                             random.Random(5), "or-nemo-0001")
    assert record is not None
    assert record.validate_spans() == []
