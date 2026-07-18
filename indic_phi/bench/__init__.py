"""Fine-tuning benchmark: does training on Indic-PHI teach a detector real
Indic clinical PII? Model families (GLiNER / encoder token-classifier / LLM
LoRA) x training arms (zero-shot / indicphi / ai4privacy / mix) x eval arms
(held-out, cross-generator, real-text transfer). See scripts/bench_*.py."""

from .data import read_arm, release_arm, window_rows, write_arm
from .labels import BENCH_LABELS, GROUPS, TAXONOMY_TO_BENCH, to_group
from .metrics import Accumulator, match, prf

__all__ = [
    "BENCH_LABELS", "GROUPS", "TAXONOMY_TO_BENCH", "to_group",
    "Accumulator", "match", "prf",
    "read_arm", "release_arm", "window_rows", "write_arm",
]
