"""Dataset export.

Release format is tabular: one Parquet per split (train/validation/test —
`datasets.load_dataset` maps them to splits by filename) plus a flat CSV of
the same rows for spreadsheet viewing. JSONL remains the intermediate shard
format only; `read_release` still reads legacy JSONL releases.
"""

from __future__ import annotations

import csv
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


def read_parquet(path: Path) -> list[Record]:
    records = []
    for row in pq.read_table(path).to_pylist():
        row["generation"] = json.loads(row["generation"])
        row["scores"] = json.loads(row["scores"])
        records.append(Record.from_dict(row))
    return records


def write_csv(records: list[Record], path: Path) -> None:
    """Flat rows-and-columns view; nested fields serialized as JSON strings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [f.name for f in _SCHEMA] + ["n_entities"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            d = asdict(r)
            d["entities"] = json.dumps(d["entities"], ensure_ascii=False)
            d["generation"] = json.dumps(d["generation"], ensure_ascii=False)
            d["scores"] = json.dumps(d["scores"], ensure_ascii=False)
            d["n_entities"] = len(r.entities)
            writer.writerow(d)


def read_release(release_dir: Path) -> list[Record]:
    """Load a release: split Parquets, else any Parquet, else legacy JSONL."""
    split_files = [p for split in config.sampling_plan()["splits"]
                   if (p := release_dir / f"{split}.parquet").exists()]
    for paths in (split_files,
                  sorted(release_dir.glob("*.parquet")),
                  sorted(release_dir.glob("indic_phi_*.jsonl"))):
        if paths:
            reader = read_jsonl if paths[0].suffix == ".jsonl" else read_parquet
            return [r for p in paths for r in reader(p)]
    return []


def export_release(records: list[Record], out_dir: Path) -> dict[str, str]:
    """Write one Parquet per split + a flat CSV; return written paths."""
    assign_splits(records)
    written = {}
    for split in sorted({r.split for r in records}):
        subset = [r for r in records if r.split == split]
        p = out_dir / f"{split}.parquet"
        write_parquet(subset, p)
        written[f"parquet_{split}"] = str(p)
    csv_path = out_dir / "indic_phi.csv"
    write_csv(records, csv_path)
    written["csv"] = str(csv_path)
    return written
