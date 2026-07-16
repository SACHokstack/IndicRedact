"""Deduplication: exact (normalized hash) + near-duplicate (MinHash LSH).

This is the lightweight in-process path; `nemo-curator` (optional extra) covers
the same ground GPU-accelerated for the full-scale run.
"""

from __future__ import annotations

import hashlib
import re

from datasketch import MinHash, MinHashLSH

from ..schema import Record

_WS_RE = re.compile(r"\s+")
NEAR_DUP_THRESHOLD = 0.9
_NUM_PERM = 128


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _shingles(text: str, k: int = 5):
    text = _normalize(text)
    for i in range(max(1, len(text) - k + 1)):
        yield text[i:i + k].encode("utf-8")


def _minhash(text: str) -> MinHash:
    mh = MinHash(num_perm=_NUM_PERM)
    for sh in _shingles(text):
        mh.update(sh)
    return mh


def dedup(records: list[Record]) -> tuple[list[Record], dict]:
    """Keep first occurrence of exact and near duplicates; return (kept, stats)."""
    kept: list[Record] = []
    seen_hashes: set[str] = set()
    lsh = MinHashLSH(threshold=NEAR_DUP_THRESHOLD, num_perm=_NUM_PERM)
    exact_dropped = near_dropped = 0

    for record in records:
        digest = hashlib.sha256(_normalize(record.text).encode()).hexdigest()
        if digest in seen_hashes:
            exact_dropped += 1
            continue
        mh = _minhash(record.text)
        if lsh.query(mh):
            near_dropped += 1
            continue
        seen_hashes.add(digest)
        lsh.insert(record.id, mh)
        kept.append(record)

    return kept, {"exact_dropped": exact_dropped, "near_dropped": near_dropped,
                  "kept": len(kept)}
