"""Dataset export: JSONL (canonical) + Parquet (analytics/HF-friendly)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .. import config
from ..schema import Record

_ENTITY_TYPE = pa.list_(pa.struct([
    ("start", pa.int32()), ("end", pa.int32()),
    ("label", pa.string()), ("value", pa.string()),
]))

_SCHEMA = pa.schema([
    ("id", pa.string()), ("language", pa.string()), ("script", pa.string()),
    ("tier", pa.int8()), ("doc_type", pa.string()), ("persona_id", pa.string()),
    ("text", pa.string()), ("entities", _ENTITY_TYPE),
    ("code_switch_profile", pa.string()), ("generation", pa.string()),
    ("scores", pa.string()), ("split", pa.string()),
])


def assign_splits(records: list[Record]) -> None:
    """Deterministic hash-based split assignment per sampling_plan ratios."""
    splits = config.sampling_plan()["splits"]
    names = list(splits)
    bounds, acc = [], 0.0
    for name in names:
        acc += splits[name]
        bounds.append(acc)
    for r in records:
        u = int(hashlib.sha256(r.id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        r.split = next(name for name, b in zip(names, bounds) if u <= b)


def write_jsonl(records: list[Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json() + "\n")


def read_jsonl(path: Path) -> list[Record]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(Record.from_dict(json.loads(line)))
    return records


def write_parquet(records: list[Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        d = asdict(r)
        d["generation"] = json.dumps(d["generation"], ensure_ascii=False)
        d["scores"] = json.dumps(d["scores"], ensure_ascii=False)
        rows.append(d)
    table = pa.Table.from_pylist(rows, schema=_SCHEMA)
    pq.write_table(table, path, compression="zstd")


def export_release(records: list[Record], out_dir: Path) -> dict[str, str]:
    """Write per-split JSONL + a single Parquet; return written paths."""
    assign_splits(records)
    written = {}
    for split in sorted({r.split for r in records}):
        subset = [r for r in records if r.split == split]
        p = out_dir / f"indic_phi_{split}.jsonl"
        write_jsonl(subset, p)
        written[f"jsonl_{split}"] = str(p)
    pq_path = out_dir / "indic_phi.parquet"
    write_parquet(records, pq_path)
    written["parquet"] = str(pq_path)
    return written
