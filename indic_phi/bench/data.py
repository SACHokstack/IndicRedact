"""Benchmark arm construction: one unified JSONL row format for every arm.

Row: {"text": str, "entities": [{"start", "end", "label"}], "language": str,
      "source": str, "level": "label" | "group"}

`level` says how the arm is scored — "label" for arms in the bench label space
(our releases, ai4privacy) and "group" for transfer arms whose gold is only
PER/LOC/ORG-grained (Naamapadam).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from ..export.writer import read_release
from .labels import NAAMAPADAM_TO_GROUP, TAXONOMY_TO_BENCH, normalize_ai4privacy

log = logging.getLogger("bench.data")

_TOKEN = re.compile(r"\S+")


def write_arm(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("%s: %d rows, %d entities", path.name, len(rows),
             sum(len(r["entities"]) for r in rows))
    return path


def read_arm(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokens_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Whitespace tokens as (token, char_start, char_end)."""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def char_span_to_token_span(tokens: list[tuple[str, int, int]],
                            start: int, end: int) -> tuple[int, int] | None:
    """Inclusive token index range covering [start, end), None if no overlap."""
    idx = [i for i, (_, s, e) in enumerate(tokens) if s < end and start < e]
    return (idx[0], idx[-1]) if idx else None


def window_rows(row: dict, max_tokens: int = 250) -> list[dict]:
    """Split a document row into <=max_tokens-token windows on line boundaries
    (models in the harness have 384-512-token limits). Entities crossing a
    window boundary are dropped — rare, and never silently mislabeled."""
    tokens = tokens_with_offsets(row["text"])
    if len(tokens) <= max_tokens:
        return [row]
    out, buf_start, buf_tokens, pos = [], 0, 0, 0
    boundaries = []
    for line in row["text"].splitlines(keepends=True):
        n = len(_TOKEN.findall(line))
        if buf_tokens and buf_tokens + n > max_tokens:
            boundaries.append((buf_start, pos))
            buf_start, buf_tokens = pos, 0
        buf_tokens += n
        pos += len(line)
    boundaries.append((buf_start, pos))
    for w_start, w_end in boundaries:
        ents = [{"start": e["start"] - w_start, "end": e["end"] - w_start,
                 "label": e["label"]}
                for e in row["entities"]
                if e["start"] >= w_start and e["end"] <= w_end]
        text = row["text"][w_start:w_end]
        if text.strip():
            out.append({**row, "text": text, "entities": ents})
    return out


def release_arm(release_dir: Path, splits: set[str] | None = None) -> list[dict]:
    """Unified rows from an Indic-PHI release, taxonomy labels mapped to the
    bench space (unmapped categories are skipped)."""
    rows = []
    for rec in read_release(release_dir):
        if splits and rec.split not in splits:
            continue
        entities = [{"start": e.start, "end": e.end,
                     "label": TAXONOMY_TO_BENCH[e.label]}
                    for e in rec.entities if e.label in TAXONOMY_TO_BENCH]
        rows.append({"text": rec.text, "entities": entities,
                     "language": rec.language, "source": release_dir.name,
                     "level": "label"})
    return rows


def bio_to_spans(tokens: list[str], tags: list[str]) -> tuple[str, list[dict]]:
    """Join BIO-tagged tokens into text + char-span entities (group labels)."""
    text, entities, pos = [], [], 0
    open_span = None
    for token, tag in zip(tokens, tags):
        if text:
            pos += 1  # the joining space
        start, end = pos, pos + len(token)
        text.append(token)
        pos = end
        kind, _, ent = tag.partition("-")
        group = NAAMAPADAM_TO_GROUP.get(ent)
        if kind == "B" and group:
            if open_span:
                entities.append(open_span)
            open_span = {"start": start, "end": end, "label": group}
        elif kind == "I" and group and open_span and open_span["label"] == group:
            open_span["end"] = end
        else:
            if open_span:
                entities.append(open_span)
            open_span = None
    if open_span:
        entities.append(open_span)
    return " ".join(text), entities


_NAAMAPADAM_URL = ("https://huggingface.co/datasets/ai4bharat/naamapadam/"
                   "resolve/main/data/{lang}_IndicNER_v1.0.zip")
NAAMAPADAM_CACHE = Path("data/bench/naamapadam")


def naamapadam_arm(language: str, split: str = "test",
                   max_rows: int | None = 1000,
                   cache_dir: Path = NAAMAPADAM_CACHE) -> list[dict]:
    """Real-text transfer arm from ai4bharat/naamapadam (group-level gold).

    The hub repo only ships a legacy loading script plus per-language zips of
    JSONL ({"words": [...], "ner": ["B-LOC", ...]}), so the zip is fetched
    and cached directly."""
    import io
    import urllib.request
    import zipfile

    path = cache_dir / f"{language}_{split}.json"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        url = _NAAMAPADAM_URL.format(lang=language)
        log.info("fetching %s", url)
        with urllib.request.urlopen(url, timeout=300) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        member = f"{language}_{split}.json"
        path.write_bytes(archive.read(member))

    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            text, entities = bio_to_spans(ex["words"], ex["ner"])
            if entities:  # sentences without entities teach/score nothing here
                rows.append({"text": text, "entities": entities,
                             "language": language, "source": "naamapadam",
                             "level": "group"})
            if max_rows and len(rows) >= max_rows:
                break
    return rows


def ai4privacy_arm(max_rows: int = 5000,
                   dataset: str = "ai4privacy/pii-masking-300k") -> list[dict]:
    """Baseline training arm from ai4privacy, mapped into the bench space."""
    from datasets import load_dataset  # deferred: needs --extra bench

    ds = load_dataset(dataset, split="train", streaming=True)
    rows = []
    for ex in ds:
        text = ex.get("source_text") or ex.get("text") or ""
        masks = ex.get("privacy_mask") or []
        if isinstance(masks, dict):  # columnar variant
            masks = [dict(zip(masks, vals)) for vals in zip(*masks.values())]
        entities = []
        for m in masks:
            label = normalize_ai4privacy(str(m.get("label", "")))
            start, end = m.get("start"), m.get("end")
            if label and isinstance(start, int) and isinstance(end, int) \
                    and 0 <= start < end <= len(text):
                entities.append({"start": start, "end": end, "label": label})
        if text and entities:
            rows.append({"text": text, "entities": entities,
                         "language": ex.get("language", "?"),
                         "source": "ai4privacy", "level": "label"})
        if len(rows) >= max_rows:
            break
    return rows
