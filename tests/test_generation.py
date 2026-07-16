import random

import pytest

from indic_phi import config
from indic_phi.generation import GenerationStats, generate_record, mock_client
from indic_phi.personas import sample_personas

SLICE = [("hi", "Deva"), ("ta", "Taml"), ("or", "Orya"), ("hinglish", "Latn")]


@pytest.fixture(scope="module")
def client():
    return mock_client("generator")


@pytest.mark.parametrize("lang,script", SLICE)
@pytest.mark.parametrize("doc_type", ["discharge_summary", "opd_prescription"])
def test_mock_generation_end_to_end(client, lang, script, doc_type):
    persona = sample_personas(lang, script, 1, seed=5)[0]
    provenance: set[str] = set()
    stats = GenerationStats()
    record = generate_record(
        persona, doc_type, client, random.Random(9),
        record_id=f"{lang}-{doc_type}-0001", provenance=provenance, stats=stats,
    )
    assert record is not None
    assert record.validate_spans() == []
    assert record.language == lang and record.doc_type == doc_type
    required = set(config.doc_types()[doc_type]["required"])
    labels = {e.label for e in record.entities}
    assert required <= labels
    assert provenance  # values logged for the leakage audit
    # repeated placeholder in mock doc -> same value both times
    first = [e for e in record.entities if e.label == record.entities[0].label]
    assert len({e.value for e in first}) == 1


def test_record_json_roundtrip(client):
    from indic_phi.schema import Record
    import json
    persona = sample_personas("hi", "Deva", 1, seed=5)[0]
    record = generate_record(persona, "opd_prescription", client, random.Random(3), "hi-x-1")
    restored = Record.from_dict(json.loads(record.to_json()))
    assert restored.text == record.text
    assert restored.validate_spans() == []
