#!/usr/bin/env python3
"""External validation, generative arm: run a GDR rewriter (arXiv:2509.08653)
over an Indic-PHI release and score anonymization against our gold spans.

Metrics (adapted from the paper's PII benchmark, section 4.1):
  span-edit recall  — fraction of gold PII spans the rewrite actually changed
                      (diff opcodes overlapping the span). Primary number.
  value removal     — fraction of gold PII values no longer present verbatim
                      (crude for short/generic values like AGE; per-category
                      tables make that visible).
  over-edit rate    — fraction of non-PII characters changed (the paper's
                      precision analog: a perfect refiner edits only PII).

Offline harness check (mock digit-blind refiner):
    uv run scripts/eval_gdr.py --release data/smoke4 --mock
Real run (needs GEMINI_API_KEY or NVIDIA_API_KEY in .env):
    uv run scripts/eval_gdr.py --release data/slice_v1 --prompt indic
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_phi import config
from indic_phi.export.writer import read_jsonl
from indic_phi.generation import ChatClient, mock_client
from indic_phi.refinement import GDR_PROMPTS, refine_text

log = logging.getLogger("eval_gdr")


def _edited_ranges(original: str, refined: str) -> list[tuple[int, int]]:
    """Ranges of `original` touched by the rewrite (replace/delete opcodes)."""
    sm = difflib.SequenceMatcher(None, original, refined, autojunk=False)
    return [(i1, i2) for tag, i1, i2, _, _ in sm.get_opcodes() if tag in ("replace", "delete")]


def _overlaps(ranges: list[tuple[int, int]], start: int, end: int) -> bool:
    return any(i1 < end and start < i2 for i1, i2 in ranges)


def _norm(s: str) -> str:
    return " ".join(s.split())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("data/release"))
    parser.add_argument("--prompt", choices=sorted(GDR_PROMPTS), default="indic")
    parser.add_argument("--mock", action="store_true", help="offline mock refiner")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="report path (default: <release>/gdr_eval_<prompt>.md)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config.load_dotenv()

    records = []
    for path in sorted(args.release.glob("indic_phi_*.jsonl")):
        records.extend(read_jsonl(path))
    if not records:
        log.error("no indic_phi_*.jsonl records under %s", args.release)
        return 1
    if args.max_docs:
        records = records[: args.max_docs]

    client = mock_client("refiner") if args.mock else ChatClient("refiner")
    log.info("GDR eval: %d records, prompt=%s, mock=%s", len(records), args.prompt, args.mock)

    # (scope_key) -> [spans_edited, values_removed, n_gold]
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    over_edit_chars = 0
    non_pii_chars = 0
    refined_pairs = []
    for n, rec in enumerate(records, 1):
        refined = refine_text(client, rec.text, prompt=args.prompt)
        refined_pairs.append({"id": rec.id, "refined_text": refined})
        edited = _edited_ranges(rec.text, refined)
        refined_norm = _norm(refined)

        for e in rec.entities:
            span_hit = _overlaps(edited, e.start, e.end)
            removed = _norm(e.value) not in refined_norm
            for key in ("ALL", f"lang:{rec.language}", f"label:{e.label}"):
                a = acc[key]
                a[0] += span_hit
                a[1] += removed
                a[2] += 1

        gold_chars = set()
        for e in rec.entities:
            gold_chars.update(range(e.start, e.end))
        doc_over = sum(max(0, (i2 - i1) - len(gold_chars & set(range(i1, i2))))
                       for i1, i2 in edited)
        over_edit_chars += doc_over
        non_pii_chars += len(rec.text) - len(gold_chars)
        if n % 25 == 0:
            log.info("  %d/%d docs", n, len(records))

    def row(key: str) -> dict:
        edited_n, removed_n, gold_n = acc[key]
        return {"span_edit_recall": round(edited_n / gold_n, 4) if gold_n else 0.0,
                "value_removal": round(removed_n / gold_n, 4) if gold_n else 0.0,
                "gold": gold_n}

    metrics = {key: row(key) for key in acc}
    metrics["over_edit_rate"] = round(over_edit_chars / non_pii_chars, 4) if non_pii_chars else 0.0

    out = args.out or args.release / f"gdr_eval_{args.prompt}.md"
    if out.is_dir():
        out = out / f"gdr_eval_{args.prompt}.md"
    m = metrics["ALL"]
    lines = [
        "# GDR (generative refinement) external validation",
        "",
        f"- **Prompt arm**: `{args.prompt}`" + ("  (mock refiner)" if args.mock else ""),
        f"- **Records**: {len(records)} from `{args.release}`",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Span-edit recall | {m['span_edit_recall']:.3f} |",
        f"| Value removal | {m['value_removal']:.3f} |",
        f"| Over-edit rate (non-PII chars changed) | {metrics['over_edit_rate']:.4f} |",
        f"| Gold spans | {m['gold']} |",
        "", "## Per language", "",
        "| Language | Span-edit recall | Value removal | Gold |", "|---|---|---|---|",
    ]
    for key in sorted(k for k in acc if k.startswith("lang:")):
        r = metrics[key]
        lines.append(f"| {key[5:]} | {r['span_edit_recall']:.3f} | "
                     f"{r['value_removal']:.3f} | {r['gold']} |")
    lines += ["", "## Per PII category", "",
              "| Category | Span-edit recall | Value removal | Gold |", "|---|---|---|---|"]
    for key in sorted(k for k in acc if k.startswith("label:")):
        r = metrics[key]
        lines.append(f"| {key[6:]} | {r['span_edit_recall']:.3f} | "
                     f"{r['value_removal']:.3f} | {r['gold']} |")
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out.with_suffix(".refined.jsonl"), "w", encoding="utf-8") as f:
        for pair in refined_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    log.info("wrote %s", out)
    log.info("headline: span-edit recall %.3f, over-edit rate %.4f over %d gold spans",
             m["span_edit_recall"], metrics["over_edit_rate"], m["gold"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
