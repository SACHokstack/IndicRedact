"""Wave-0 scale-out changes: new identifier categories, clinical-domain axis,
coverage-steered placeholder selection, confusable lang-ID gate, and the
low-resource generation_mode flag. All offline."""

import random
from collections import Counter

from indic_phi import config
from indic_phi.generation import generate_record, mock_client
from indic_phi.generation.prompts import DOMAINS, choose_domain, choose_placeholders
from indic_phi.identifiers import clinical, national
from indic_phi.verification import generation_mode, sarvam


def test_gstin_roundtrip_and_checksum():
    rng = random.Random(7)
    for state in ("MH", "TN", "OD", "UP", "ZZ"):  # ZZ -> random fallback
        value = national.generate_gstin(rng, state)
        assert national.validate_gstin(value), value
        assert len(value) == 15 and value[13] == "Z"
        # tampering any body char must break the checksum
        tampered = ("9" if value[3] != "9" else "8") + value[1:]
        assert not national.validate_gstin(tampered[:14] + value[14]) or \
            tampered[:14] == value[:14]
    assert national.generate_gstin(random.Random(1), "MH").startswith("27")


def test_new_clinical_ids_roundtrip():
    rng = random.Random(11)
    pairs = [(clinical.generate_bed_number, clinical.validate_bed_number),
             (clinical.generate_ward_number, clinical.validate_ward_number),
             (clinical.generate_encounter_id, clinical.validate_encounter_id),
             (clinical.generate_appointment_id, clinical.validate_appointment_id)]
    for gen, val in pairs:
        for _ in range(30):
            value = gen(rng)
            assert val(value), value
        assert not val("nonsense-123")


def test_domain_deterministic_and_stamped(persona):
    a = choose_domain(random.Random(42))
    b = choose_domain(random.Random(42))
    assert a == b
    assert a[0] in DOMAINS and a[1] in DOMAINS[a[0]]

    record = generate_record(persona, "opd_prescription", mock_client("generator"),
                             random.Random(5), "hi-w0-0001")
    assert record is not None
    assert record.generation["domain"] in DOMAINS
    assert record.generation["generation_mode"] == "standard"
    assert record.generation["prompt_version"] == "gen-v3"


def test_coverage_steering_reaches_rare_categories():
    doc_types = list(config.doc_types(slice_only=True))
    all_optional = {c for d in doc_types for c in config.doc_types()[d]["optional"]}

    def optionals_hit(coverage_on: bool) -> set[str]:
        rng = random.Random(99)
        coverage: dict[str, int] = {} if coverage_on else None
        hit = set()
        for i in range(200):
            dt = doc_types[i % len(doc_types)]
            chosen = choose_placeholders(dt, rng, coverage)
            hit.update(set(chosen) - set(config.doc_types()[dt]["required"]))
        return hit

    steered = optionals_hit(True)
    assert len(steered) / len(all_optional) >= 0.9
    # steering also flattens the distribution vs uniform (same budget)
    assert len(steered) >= len(optionals_hit(False))


def test_confusable_lang_id_gate(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    monkeypatch.setattr(sarvam, "identify_language", lambda text: "mr-IN")
    result = sarvam.check_language("रोगी का नाम", "hi")   # hi accepts mr-IN
    assert result["passed"] and result["confusable"]
    result = sarvam.check_language("രോഗി", "ml")           # ml does not
    assert not result["passed"] and not result["confusable"]
    monkeypatch.setattr(sarvam, "identify_language", lambda text: "hi-IN")
    result = sarvam.check_language("रोगी का नाम", "hi")
    assert result["passed"] and not result["confusable"]


def test_generation_mode_flag():
    assert generation_mode("hi") == "standard"
    assert generation_mode("hinglish") == "standard"      # tier 4 by design
    assert generation_mode("sat") == "low_resource_unverified"   # tier 3
    assert generation_mode("mai") == "low_resource_unverified"   # no lang-ID


def test_new_categories_in_taxonomy_and_doc_types():
    taxonomy = set(config.taxonomy())
    new = {"VILLAGE", "GSTIN", "ASHA_WORKER_NAME", "BED_NUMBER", "WARD_NUMBER",
           "ENCOUNTER_ID", "APPOINTMENT_ID"}
    assert new <= taxonomy
    placed = {c for d in config.doc_types().values()
              for c in list(d["required"]) + list(d.get("optional", []))}
    assert new <= placed
    assert len(config.doc_types(slice_only=True)) == 7   # all doc types enabled
