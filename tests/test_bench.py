"""Benchmark harness offline tests: label spaces, span/token conversion,
BIO reconstruction, windowing, and group-level matching. No downloads, no GPU."""

from pathlib import Path

import pytest

from indic_phi import config
from indic_phi.bench.data import (
    bio_to_spans, char_span_to_token_span, read_arm, release_arm,
    tokens_with_offsets, window_rows, write_arm,
)
from indic_phi.bench.labels import (
    BENCH_LABELS, TAXONOMY_TO_BENCH, normalize_ai4privacy, to_group,
)
from indic_phi.bench.metrics import Accumulator, match


def test_taxonomy_mapping_covers_taxonomy():
    categories = set(config.taxonomy())
    assert set(TAXONOMY_TO_BENCH) == categories
    assert all(v in BENCH_LABELS for v in TAXONOMY_TO_BENCH.values())


def test_ai4privacy_normalization():
    assert normalize_ai4privacy("GIVENNAME1") == "person name"
    assert normalize_ai4privacy("telephonenum") == "phone number"
    assert normalize_ai4privacy("PASSWORD") is None       # out of scope
    assert normalize_ai4privacy("NO_SUCH_LABEL") is None  # unknown -> skipped


def test_token_offsets_and_span_conversion():
    text = "रोगी का नाम राम कुमार है"
    tokens = tokens_with_offsets(text)
    assert [t for t, _, _ in tokens] == ["रोगी", "का", "नाम", "राम", "कुमार", "है"]
    start = text.index("राम")
    end = start + len("राम कुमार")
    assert char_span_to_token_span(tokens, start, end) == (3, 4)
    assert char_span_to_token_span(tokens, 999, 1000) is None


def test_bio_to_spans_reconstructs_group_entities():
    tokens = ["राम", "कुमार", "जयपुर", "में", "रहते", "हैं"]
    tags = ["B-PER", "I-PER", "B-LOC", "O", "O", "O"]
    text, entities = bio_to_spans(tokens, tags)
    assert text == "राम कुमार जयपुर में रहते हैं"
    assert [(text[e["start"]:e["end"]], e["label"]) for e in entities] == \
        [("राम कुमार", "person"), ("जयपुर", "location")]


def test_window_rows_preserves_span_validity():
    line = "मरीज का नाम कमला देवी है और उनका पता जयपुर है\n"
    text = line * 60  # far over the window budget
    name_at = text.index("कमला देवी")
    row = {"text": text, "language": "hi", "level": "label",
           "entities": [{"start": name_at, "end": name_at + len("कमला देवी"),
                         "label": "person name"}]}
    windows = window_rows(row, max_tokens=100)
    assert len(windows) > 1
    total_entities = 0
    for w in windows:
        for e in w["entities"]:
            assert w["text"][e["start"]:e["end"]] == "कमला देवी"
            total_entities += 1
    assert total_entities == 1


def test_group_level_matching():
    gold = [{"start": 0, "end": 9, "label": "person"}]
    pred_person = [{"start": 0, "end": 4, "label": "doctor name"}]
    pred_other = [{"start": 0, "end": 4, "label": "phone number"}]
    assert match(gold, pred_person, lenient=True, level="group") == (1, 1, 1)
    assert match(gold, pred_other, lenient=True, level="group") == (0, 1, 1)
    assert to_group("city or district") == "location"


@pytest.mark.skipif(not Path("data/dd_sarvam_release").exists(),
                    reason="needs a local release (data/ is not in git)")
def test_release_arm_and_roundtrip(tmp_path: Path):
    rows = release_arm(Path("data/dd_sarvam_release"))
    assert rows and all(r["level"] == "label" for r in rows)
    for r in rows:
        for e in r["entities"]:
            assert e["label"] in BENCH_LABELS
            assert 0 <= e["start"] < e["end"] <= len(r["text"])
    path = write_arm(rows, tmp_path / "arm.jsonl")
    assert read_arm(path) == rows


def test_accumulator_slices():
    acc = Accumulator()
    gold = [{"start": 0, "end": 5, "label": "person name"}]
    pred = [{"start": 1, "end": 5, "label": "person name"}]
    acc.add(gold, pred, level="label", scopes=["ALL", "lang:hi"])
    acc.add_label_recall(gold, pred)
    m = acc.metrics()
    assert m["ALL"]["lenient"]["tp"] == 1
    assert m["ALL"]["exact"]["tp"] == 0
    assert m["lang:hi"]["lenient"]["recall"] == 1.0
    assert m["label:person name"]["lenient"]["gold"] == 1
