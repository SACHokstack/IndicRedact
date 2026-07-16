"""Quality report: stage funnel, per-language stats, category coverage, examples."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ..schema import Record


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "–"


def build_report(
    records: list[Record],
    funnel: dict[str, int],
    audit_summary: dict,
    n_examples: int = 3,
) -> str:
    lines = ["# Indic-PHI Quality Report", ""]

    raw = funnel.get("generated_raw", 0)
    lines += ["## Stage funnel", "", "| Stage | Records | Rate vs raw |", "|---|---|---|"]
    for stage, count in funnel.items():
        lines.append(f"| {stage} | {count} | {_pct(count, raw)} |")
    lines.append("")

    lines += ["## Leakage / annotation audit", ""]
    for k, v in audit_summary.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")

    lines += ["## Per-language", "",
              "| Language | Records | Avg entities/doc | Avg judge overall | Doc types |",
              "|---|---|---|---|---|"]
    by_lang: dict[str, list[Record]] = {}
    for r in records:
        by_lang.setdefault(r.language, []).append(r)
    for lang, rs in sorted(by_lang.items()):
        ents = sum(len(r.entities) for r in rs) / len(rs)
        judged = [r.scores["judge"]["overall"] for r in rs if "judge" in r.scores]
        avg_judge = f"{sum(judged) / len(judged):.2f}" if judged else "n/a"
        dts = ", ".join(sorted({r.doc_type for r in rs}))
        lines.append(f"| {lang} | {len(rs)} | {ents:.1f} | {avg_judge} | {dts} |")
    lines.append("")

    cat_counts = Counter(e.label for r in records for e in r.entities)
    lines += ["## PII category coverage", "", "| Category | Spans |", "|---|---|"]
    for cat, n in cat_counts.most_common():
        lines.append(f"| {cat} | {n} |")
    lines.append("")

    lines += ["## Examples", ""]
    seen_langs: set[str] = set()
    shown = 0
    for r in records:
        if r.language in seen_langs or shown >= n_examples:
            continue
        seen_langs.add(r.language)
        shown += 1
        ent_view = ", ".join(f"{e.label}={e.value!r}" for e in r.entities[:8])
        text = r.text if len(r.text) <= 700 else r.text[:700] + " …"
        lines += [f"### {r.id} ({r.language}, {r.doc_type})", "", "```", text, "```",
                  "", f"Entities ({len(r.entities)}): {ent_view}", ""]

    return "\n".join(lines)


def write_report(path: Path, *args, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(*args, **kwargs), encoding="utf-8")
