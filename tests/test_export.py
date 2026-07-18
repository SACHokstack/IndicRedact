"""Release export: per-split Parquet + flat CSV, round-trip, legacy JSONL read."""

import csv
import json
import random

from indic_phi.export.writer import (
    export_release, read_release, write_jsonl,
)
from indic_phi.generation import generate_record, mock_client
from indic_phi.personas import sample_personas


def _records(n=6):
    client = mock_client("generator")
    personas = sample_personas("hi", "Deva", n, seed=31)
    return [
        generate_record(p, "opd_prescription", client, random.Random(i), f"hi-x-{i:04d}")
        for i, p in enumerate(personas)
    ]


def test_export_release_is_tabular(tmp_path):
    records = _records()
    written = export_release(records, tmp_path)

    # canonical release is rows-and-columns: split Parquets + CSV, no JSONL
    assert not list(tmp_path.glob("*.jsonl"))
    assert written["csv"].endswith("indic_phi.csv")
    parquets = list(tmp_path.glob("*.parquet"))
    assert parquets
    assert {p.stem for p in parquets} <= {"train", "validation", "test"}

    with open(tmp_path / "indic_phi.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(records)
    assert {"id", "language", "text", "entities", "split", "n_entities"} <= set(rows[0])
    ents = json.loads(rows[0]["entities"])
    assert int(rows[0]["n_entities"]) == len(ents)


def test_release_roundtrip(tmp_path):
    records = _records()
    export_release(records, tmp_path)
    restored = read_release(tmp_path)
    assert {r.id for r in restored} == {r.id for r in records}
    by_id = {r.id: r for r in records}
    for r in restored:
        assert r.validate_spans() == []
        orig = by_id[r.id]
        assert r.text == orig.text
        assert r.entities == orig.entities
        assert r.generation == orig.generation
        assert r.split in {"train", "validation", "test"}


def test_read_release_legacy_jsonl(tmp_path):
    records = _records(3)
    write_jsonl(records, tmp_path / "indic_phi_train.jsonl")
    restored = read_release(tmp_path)
    assert {r.id for r in restored} == {r.id for r in records}
