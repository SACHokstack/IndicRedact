import random

from indic_phi import config
from indic_phi.identifiers.registry import GENERATORS
from indic_phi.substitution import find_unknown_placeholders, substitute

KNOWN = set(GENERATORS)

TEMPLATE = (
    "रोगी {{PATIENT_NAME}} (आयु {{AGE}}, {{GENDER}}), आधार संख्या {{AADHAAR}}, "
    "को दिनांक {{ADMISSION_DATE}} को {{HOSPITAL_NAME}} में भर्ती किया गया। "
    "{{PATIENT_NAME}} के पिता {{RELATIVE_NAME}} से मोबाइल {{MOBILE}} पर संपर्क करें। "
    "छुट्टी दिनांक: {{DISCHARGE_DATE}}।"
)


def test_span_invariant(persona):
    result = substitute(TEMPLATE, persona, KNOWN, random.Random(7))
    assert "{{" not in result.text
    for e in result.entities:
        assert result.text[e.start:e.end] == e.value, e


def test_repeated_placeholder_same_value(persona):
    result = substitute(TEMPLATE, persona, KNOWN, random.Random(7))
    names = [e.value for e in result.entities if e.label == "PATIENT_NAME"]
    assert len(names) == 2 and names[0] == names[1]


def test_indexed_placeholder_distinct(persona):
    text = "गवाह: {{MOBILE_1}} तथा {{MOBILE_2}}"
    result = substitute(text, persona, KNOWN, random.Random(7))
    mobiles = [e.value for e in result.entities if e.label == "MOBILE"]
    assert len(mobiles) == 2 and mobiles[0] != mobiles[1]


def test_admission_not_after_discharge_within_doc(persona):
    # memoized pair must be coherent regardless of order in text
    from datetime import datetime
    for seed in range(20):
        result = substitute(
            "छुट्टी: {{DISCHARGE_DATE}} भर्ती: {{ADMISSION_DATE}}",
            persona, KNOWN, random.Random(seed),
        )
        values = {e.label: e.value for e in result.entities}
        def parse(v):
            for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %b %Y"):
                try:
                    return datetime.strptime(v, fmt)
                except ValueError:
                    continue
            raise AssertionError(f"unparseable date {v!r}")
        assert parse(values["ADMISSION_DATE"]) <= parse(values["DISCHARGE_DATE"])


def test_unknown_placeholder_detected(persona):
    text = "नाम: {{PATIENT_NAME}} कुछ: {{NOT_A_CATEGORY}} और {SHOUTY_BRACE}"
    result = substitute(text, persona, KNOWN, random.Random(7))
    assert "{{NOT_A_CATEGORY}}" in result.unknown_placeholders
    assert "{SHOUTY_BRACE}" in result.unknown_placeholders


def test_provenance_collected(persona):
    provenance: set[str] = set()
    result = substitute(TEMPLATE, persona, KNOWN, random.Random(7), provenance=provenance)
    assert set(result.values_used.values()) <= provenance


def test_every_taxonomy_category_has_generator(persona):
    taxonomy = set(config.taxonomy())
    missing = taxonomy - set(GENERATORS)
    assert not missing, f"taxonomy categories without generators: {missing}"
    extra = set(GENERATORS) - taxonomy
    assert not extra, f"generators without taxonomy entry: {extra}"
    # and every generator must actually produce a valid value for a real persona
    rng = random.Random(3)
    text = " ".join("{{%s}}" % c for c in sorted(taxonomy))
    result = substitute(text, persona, set(GENERATORS), rng)
    assert len(result.entities) == len(taxonomy)
    for e in result.entities:
        assert result.text[e.start:e.end] == e.value
