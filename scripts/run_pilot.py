#!/usr/bin/env python3
"""End-to-end vertical-slice pilot.

personas -> generation (placeholders) -> substitution -> script check
-> [Sarvam lang-ID if key set] -> heuristic filters -> dedup -> LLM judge
-> leakage audit -> split assignment -> JSONL + Parquet + quality report.

Offline smoke test (no API keys):
    uv run scripts/run_pilot.py --mock --languages hi --n-docs 20
Full slice with real models (.env with NVIDIA_API_KEY / SARVAM_API_KEY / GEMINI_API_KEY):
    uv run scripts/run_pilot.py
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_phi import config
from indic_phi.curation import audit_records, dedup, drop_flagged, filter_reason
from indic_phi.export import export_release, write_report
from indic_phi.generation import ChatClient, GenerationStats, generate_record, mock_client
from indic_phi.judge import MIN_OVERALL, score_record
from indic_phi.personas import sample_personas
from indic_phi.verification import check_script, sarvam

log = logging.getLogger("pilot")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="*", default=None,
                        help="language keys (default: enabled languages in languages.yaml)")
    parser.add_argument("--n-docs", type=int, default=None,
                        help="records per language (default: slice_target per language)")
    parser.add_argument("--mock", action="store_true", help="offline mock backend")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data/release"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config.load_dotenv()

    plan = config.sampling_plan()
    seed = args.seed or plan["seed"]
    languages = args.languages or list(config.languages(enabled_only=True))
    doc_types = list(config.doc_types(slice_only=True))
    weights = [config.doc_types()[d]["weight"] for d in doc_types]

    gen_client = mock_client("generator") if args.mock else ChatClient("generator")
    judge_client = None
    if not args.skip_judge:
        judge_client = mock_client("judge") if args.mock else ChatClient("judge")

    provenance: set[str] = set()
    gen_stats = GenerationStats()
    funnel = {"generated_raw": 0, "script_check": 0, "lang_id": 0,
              "heuristic_filters": 0, "dedup": 0, "judge": 0, "audit": 0}
    all_records = []

    for lang in languages:
        lang_cfg = config.languages()[lang]
        target = args.n_docs or lang_cfg.get("slice_target") or 50
        raw_target = int(target * plan["overgen_factor"])
        n_personas = max(1, raw_target // plan["docs_per_persona"]["min"] + 1)
        personas = sample_personas(lang, lang_cfg["script"], n_personas, seed)
        rng = random.Random(f"{seed}:{lang}:docs")
        log.info("[%s] generating %d raw docs from %d personas", lang, raw_target, n_personas)

        produced = 0
        records = []
        p_idx = 0
        while produced < raw_target:
            persona = personas[p_idx % len(personas)]
            p_idx += 1
            doc_type = rng.choices(doc_types, weights=weights)[0]
            record = generate_record(
                persona, doc_type, gen_client, rng,
                record_id=f"{lang}-{doc_type[:4]}-{produced:05d}",
                provenance=provenance, stats=gen_stats,
            )
            produced += 1
            if record is not None:
                records.append(record)
        funnel["generated_raw"] += len(records)

        # --- verification: script consistency (deterministic)
        kept = []
        for r in records:
            result = check_script(r.text, r.script)
            r.scores["script_check"] = {"passed": result.passed, "reason": result.reason}
            if result.passed:
                kept.append(r)
        log.info("[%s] script check kept %d/%d", lang, len(kept), len(records))
        records = kept
        funnel["script_check"] += len(records)

        # --- verification: Sarvam language ID (skips gracefully without key)
        kept = []
        for r in records:
            lid = {"checked": False, "passed": True, "detected": None}
            if not args.mock:
                lid = sarvam.check_language(r.text, r.language)
            r.scores["lang_id"] = lid
            if lid["passed"]:
                kept.append(r)
        records = kept
        funnel["lang_id"] += len(records)

        all_records.extend(records)

    # --- heuristic filters
    records = [r for r in all_records if filter_reason(r) is None]
    funnel["heuristic_filters"] = len(records)

    # --- dedup (exact + MinHash)
    records, dd_stats = dedup(records)
    funnel["dedup"] = len(records)
    log.info("dedup: %s", dd_stats)

    # --- LLM judge
    if judge_client is not None:
        judged = []
        for r in records:
            scores = score_record(r, judge_client)
            if scores["overall"] >= MIN_OVERALL:
                judged.append(r)
        records = judged
    funnel["judge"] = len(records)

    # --- leakage / annotation audit
    report = audit_records(records, provenance)
    records = drop_flagged(records, report)
    funnel["audit"] = len(records)
    log.info("audit: %s", report.summary())

    # --- export + quality report
    args.out.mkdir(parents=True, exist_ok=True)
    written = export_release(records, args.out)
    write_report(args.out / "quality_report.md", records, funnel, report.summary())
    with open(args.out / "run_meta.json", "w") as f:
        json.dump({
            "languages": languages, "seed": seed, "mock": args.mock,
            "funnel": funnel, "dedup": dd_stats,
            "generation_stats": vars(gen_stats), "written": written,
        }, f, indent=2)

    log.info("funnel: %s", funnel)
    log.info("wrote release to %s (records: %d)", args.out, len(records))
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())
