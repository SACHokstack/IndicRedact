import random

from indic_phi.curation import audit_records, dedup, drop_flagged, filter_reason
from indic_phi.generation import generate_record, mock_client
from indic_phi.judge import parse_judge_response, score_record
from indic_phi.personas import sample_personas
from indic_phi.verification import check_script


# ---------------------------------------------------------------- script check

def test_script_check_accepts_hindi():
    text = "रोगी को बुखार है। Paracetamol 500mg दिन में दो बार। आराम करने की सलाह दी गई।"
    assert check_script(text, "Deva").passed


def test_script_check_rejects_wrong_script():
    text = "রোগীর জ্বর আছে। ওষুধ দেওয়া হয়েছে। বিশ্রাম নিতে বলা হয়েছে।"  # Bengali
    assert not check_script(text, "Deva").passed


def test_script_check_rejects_all_english_for_indic():
    assert not check_script("The patient has fever and was advised rest.", "Deva").passed


def test_script_check_code_switched():
    text = "Patient ko fever hai since 3 days. Paracetamol diya, follow-up next week."
    assert check_script(text, "Latn").passed


def test_script_check_rejects_script_drift_in_code_switched():
    text = "रोगी को बुखार है और दवाई दी गई है, आराम करें। ok"
    assert not check_script(text, "Latn").passed


# ---------------------------------------------------------------- judge

def test_judge_parse_valid():
    scores = parse_judge_response(
        '{"clinical_plausibility": 4, "format_validity": 5, "language_quality": 4, '
        '"dpdp_category_accuracy": 5, "overall": 4.5, "rationale": "good"}')
    assert scores and scores["overall"] == 4.5


def test_judge_parse_computes_overall_and_rejects_garbage():
    scores = parse_judge_response(
        'noise {"clinical_plausibility": 4, "format_validity": 4, '
        '"language_quality": 4, "dpdp_category_accuracy": 4} noise')
    assert scores and scores["overall"] == 4.0
    assert parse_judge_response("I think it looks fine!") is None


def test_judge_scores_mock_record():
    persona = sample_personas("hi", "Deva", 1, seed=5)[0]
    record = generate_record(persona, "opd_prescription",
                             mock_client("generator"), random.Random(3), "hi-j-1")
    scores = score_record(record, mock_client("judge"))
    assert scores["overall"] >= 3.5
    assert record.scores["judge"]["judge_model"].startswith("mock/")


# ---------------------------------------------------------------- curation

def _records(n=6, lang="hi", script="Deva"):
    client = mock_client("generator")
    personas = sample_personas(lang, script, n, seed=8)
    out = []
    for i, p in enumerate(personas):
        r = generate_record(p, "discharge_summary", client, random.Random(i), f"{lang}-c-{i}")
        out.append(r)
    return out


def test_dedup_drops_exact_copy():
    records = _records(4)
    records.append(records[0].__class__(**{**records[0].__dict__, "id": "copy-1"}))
    kept, stats = dedup(records)
    assert stats["exact_dropped"] == 1
    assert all(r.id != "copy-1" for r in kept)


def test_filters_flag_degenerate():
    records = _records(2)
    good = records[0]
    assert filter_reason(good) is None
    bad = good.__class__(**{**good.__dict__, "text": "छोटा", "entities": []})
    assert filter_reason(bad) is not None


def test_script_check_rejects_few_stray_foreign_letters():
    # sarvam-m drift mode: a handful of Kannada/Malayalam chars inside Tamil
    text = "மருத்துவமனை ஆவணம் " * 20 + "ಔഴिता"
    result = check_script(text, "Taml")
    assert not result.passed
    assert "foreign-script letters" in result.reason


def test_filters_flag_bracket_filler_residue():
    records = _records(2)
    good = records[0]
    bad = good.__class__(**{**good.__dict__,
                            "text": good.text + "\nபெயர்: [வீட்டு முகவரி]"})
    assert filter_reason(bad) == "bracket filler residue"


# ---------------------------------------------------------------- audit

def test_audit_clean_pipeline():
    client = mock_client("generator")
    personas = sample_personas("ta", "Taml", 3, seed=2)
    provenance: set[str] = set()
    records = [
        generate_record(p, "opd_prescription", client, random.Random(i), f"ta-a-{i}",
                        provenance=provenance)
        for i, p in enumerate(personas)
    ]
    report = audit_records(records, provenance)
    assert report.clean, (report.provenance_violations, report.unannotated_hits)


def test_audit_catches_unannotated_aadhaar_and_foreign_value():
    from indic_phi.identifiers import national
    client = mock_client("generator")
    persona = sample_personas("hi", "Deva", 1, seed=2)[0]
    provenance: set[str] = set()
    record = generate_record(persona, "opd_prescription", client, random.Random(1),
                             "hi-a-0", provenance=provenance)
    # simulate the LLM having written a concrete checksum-valid Aadhaar in prose
    leaked = national.generate_aadhaar(random.Random(99))
    record.text += f"\nनोट: आधार {leaked} सत्यापित।"
    # and simulate an entity value that never came from our generators
    record.entities[0].value = record.text[record.entities[0].start:record.entities[0].end]
    tampered_provenance = provenance - {record.entities[0].value}
    report = audit_records([record], tampered_provenance)
    assert report.unannotated_hits and report.provenance_violations
    assert drop_flagged([record], report) == []
