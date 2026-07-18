"""Span matching and P/R/F1 for the benchmark: greedy 1:1 matching, exact and
lenient (character-overlap) boundary modes, at label or group granularity."""

from __future__ import annotations

from collections import defaultdict

from .labels import to_group


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def match(gold: list[dict], pred: list[dict], *, lenient: bool,
          level: str = "label") -> tuple[int, int, int]:
    """(true_positives, n_gold, n_pred). At group level, predictions are
    coarsened via to_group() and gold labels are group names already;
    ungrouped predictions can never match and only hurt precision."""
    if level == "group":
        pred = [{**p, "label": to_group(p["label"]) or p["label"]} for p in pred]
    used = [False] * len(pred)
    tp = 0
    for g in gold:
        for i, p in enumerate(pred):
            if used[i] or p["label"] != g["label"]:
                continue
            hit = overlap(p["start"], p["end"], g["start"], g["end"]) if lenient \
                else (p["start"] == g["start"] and p["end"] == g["end"])
            if hit:
                used[i] = True
                tp += 1
                break
    return tp, len(gold), len(pred)


def prf(tp: int, n_gold: int, n_pred: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "gold": n_gold, "pred": n_pred}


class Accumulator:
    """Accumulates matches across documents, sliced by scope keys."""

    def __init__(self):
        self._acc: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])

    def add(self, gold: list[dict], pred: list[dict], *, level: str,
            scopes: list[str]) -> None:
        for mode, lenient in (("exact", False), ("lenient", True)):
            tp, ng, np_ = match(gold, pred, lenient=lenient, level=level)
            for scope in scopes:
                a = self._acc[(scope, mode)]
                a[0] += tp; a[1] += ng; a[2] += np_

    def add_label_recall(self, gold: list[dict], pred: list[dict]) -> None:
        """Per-gold-label lenient recall rows (label-sliced precision is
        ill-defined when taxonomy categories share a bench label)."""
        used = [False] * len(pred)
        for g in gold:
            key = (f"label:{g['label']}", "lenient")
            self._acc[key][1] += 1
            for i, p in enumerate(pred):
                if used[i] or p["label"] != g["label"]:
                    continue
                if overlap(p["start"], p["end"], g["start"], g["end"]):
                    used[i] = True
                    self._acc[key][0] += 1
                    break

    def metrics(self) -> dict[str, dict[str, dict]]:
        out: dict[str, dict[str, dict]] = {}
        for (key, mode), (tp, ng, np_) in sorted(self._acc.items()):
            out.setdefault(key, {})[mode] = prf(tp, ng, np_)
        return out
