#!/usr/bin/env python3
"""Scale-out batch runner: sharded generation with checkpoint/resume.

Each (language, shard) is generated, verified, filtered, and judged
independently, then atomically written to <run-dir>/shards/. Re-running the
same command skips completed shards, so crashes, budget caps, and Ctrl-C lose
at most one shard of work. `finalize` merges shards with global dedup +
leakage audit into a release directory.

    uv run scripts/run_batch.py generate --run-dir data/batch_v1 --mock
    uv run scripts/run_batch.py generate --run-dir data/batch_v1 --max-requests 2000
    uv run scripts/run_batch.py finalize --run-dir data/batch_v1 --out data/release_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_phi import config
from indic_phi.curation import audit_records, dedup, drop_flagged, filter_reason
from indic_phi.export import export_release, write_report
from indic_phi.generation import ChatClient, GenerationStats, generate_record, mock_client
from indic_phi.generation.prompts import choose_placeholders
from indic_phi.judge import MIN_OVERALL, score_record
from indic_phi.personas import get_personas
from indic_phi.export.writer import read_jsonl, write_jsonl
from indic_phi.verification import check_script, sarvam

log = logging.getLogger("batch")


class BudgetExceeded(RuntimeError):
    pass


def _generate_shard(lang: str, shard_idx: int, shard_size: int, seed: int, args,
                    gen_client, judge_client) -> tuple[list, set[str], dict]:
    """One shard: generate -> script check -> lang-ID -> filters -> judge."""
    plan = config.sampling_plan()
    lang_cfg = config.languages()[lang]
    doc_types = list(config.doc_types(slice_only=True))
    weights = [config.doc_types()[d]["weight"] for d in doc_types]

    raw_target = int(shard_size * plan["overgen_factor"])
    n_personas = max(1, raw_target // plan["docs_per_persona"]["min"] + 1)
    shard_seed = int(hashlib.sha256(f"{seed}:{lang}:{shard_idx}".encode()).hexdigest()[:8], 16)
    personas = get_personas(lang, lang_cfg["script"], n_personas, shard_seed,
                            getattr(args, "persona_source", "wordlist"))
    rng = random.Random(f"{seed}:{lang}:{shard_idx}:docs")

    # deterministic work plan first, then parallel execution: each record gets
    # its own rng (seeded by record id) and its own provenance/stats to merge,
    # so concurrency never changes outputs and pipeline stages stay untouched.
    # Placeholders are coverage-steered here (serial, per-shard counter) so
    # rare optional categories surface regardless of thread schedule.
    coverage: dict[str, int] = {}
    tasks = []
    for i in range(raw_target):
        persona = personas[i % len(personas)]
        doc_type = rng.choices(doc_types, weights=weights)[0]
        placeholders = choose_placeholders(doc_type, rng, coverage)
        tasks.append((f"{lang}-s{shard_idx:04d}-{i:04d}", persona, doc_type,
                      placeholders))

    def _gen_one(task):
        record_id, persona, doc_type, placeholders = task
        local_prov: set[str] = set()
        local_stats = GenerationStats()
        record = generate_record(
            persona, doc_type, gen_client, random.Random(f"{seed}:{record_id}"),
            record_id=record_id, provenance=local_prov, stats=local_stats,
            placeholders=placeholders,
        )
        return record, local_prov, local_stats

    provenance: set[str] = set()
    stats = GenerationStats()
    funnel = {"generated_raw": 0, "script_check": 0, "lang_id": 0,
              "heuristic_filters": 0, "judge": 0}
    records = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for record, local_prov, local_stats in pool.map(_gen_one, tasks):
            provenance.update(local_prov)
            for k, v in vars(local_stats).items():
                setattr(stats, k, getattr(stats, k) + v)
            if record is not None:
                records.append(record)
    funnel["generated_raw"] = len(records)

    records = _screen_records(records, args, judge_client, funnel)
    return records, provenance, {"funnel": funnel, "generation_stats": vars(stats),
                                 "persona_source": getattr(args, "persona_source", "wordlist")}


def _screen_records(records: list, args, judge_client, funnel: dict) -> list:
    """Shared post-generation screening: script check -> lang-ID -> filters -> judge."""
    kept = []
    for r in records:
        result = check_script(r.text, r.script)
        r.scores["script_check"] = {"passed": result.passed, "reason": result.reason}
        if result.passed:
            kept.append(r)
    records = kept
    funnel["script_check"] = len(records)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        if args.mock:
            lids = [{"checked": False, "passed": True, "detected": None,
                     "confusable": False} for _ in records]
        else:
            lids = list(pool.map(lambda r: sarvam.check_language(r.text, r.language), records))
    kept = []
    for r, lid in zip(records, lids):
        r.scores["lang_id"] = lid
        if lid["passed"]:
            kept.append(r)
    records = kept
    funnel["lang_id"] = len(records)

    records = [r for r in records if filter_reason(r) is None]
    funnel["heuristic_filters"] = len(records)

    if judge_client is not None:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            verdicts = list(pool.map(lambda r: score_record(r, judge_client), records))
        records = [r for r, v in zip(records, verdicts) if v["overall"] >= MIN_OVERALL]
    funnel["judge"] = len(records)

    # confusable lang-ID (same-script hi<->mr etc.) is only trusted when the
    # judge independently confirms the language; without a judge, drop it
    kept = []
    for r in records:
        if r.scores.get("lang_id", {}).get("confusable"):
            quality = (r.scores.get("judge") or {}).get("language_quality", 0)
            if judge_client is None or quality < 4:
                continue
        kept.append(r)
    records = kept
    funnel["confusable_judge"] = len(records)
    return records


def cmd_generate(args) -> int:
    shards_dir = args.run_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    languages = args.languages or list(config.languages(enabled_only=True))
    seed = args.seed or config.sampling_plan()["seed"]

    args.persona_source = "nemotron" if args.nemotron_personas else "wordlist"

    gen_client = mock_client("generator") if args.mock else \
        ChatClient("generator", model=getattr(args, "model", None))
    judge_client = None
    if not args.skip_judge:
        judge_client = mock_client("judge") if args.mock else ChatClient("judge")

    done = skipped = 0
    try:
        for lang in languages:
            per_lang = args.per_lang or config.languages()[lang].get("slice_target") or 50
            n_shards = math.ceil(per_lang / args.shard_size)
            for idx in range(n_shards):
                shard_path = shards_dir / f"{lang}-{idx:04d}.jsonl"
                if shard_path.exists():
                    skipped += 1
                    continue
                if args.max_requests and gen_client.usage["requests"] >= args.max_requests:
                    raise BudgetExceeded(f"generator request cap {args.max_requests} reached")
                size = min(args.shard_size, per_lang - idx * args.shard_size)
                log.info("[%s] shard %d/%d (%d docs)", lang, idx + 1, n_shards, size)
                records, provenance, meta = _generate_shard(
                    lang, idx, size, seed, args, gen_client, judge_client)

                tmp = shard_path.with_suffix(".jsonl.tmp")
                write_jsonl(records, tmp)
                (shards_dir / f"{lang}-{idx:04d}.prov.txt").write_text(
                    "\n".join(sorted(provenance)), encoding="utf-8")
                meta["usage"] = dict(gen_client.usage)
                (shards_dir / f"{lang}-{idx:04d}.meta.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8")
                tmp.rename(shard_path)  # atomic completion marker
                done += 1
    except BudgetExceeded as exc:
        log.warning("stopping: %s — re-run the same command to resume", exc)

    log.info("shards done this run: %d, skipped (already complete): %d", done, skipped)
    log.info("generator usage: %s", gen_client.usage)
    return 0


def cmd_from_dd(args) -> int:
    """Post-process NeMo Data Designer output into normal shards.

    Data Designer generated the placeholder documents (see
    indic_phi/generation/data_designer.py); this runs the shared back half —
    placeholder validation, substitution, gates, judge — and writes shard files
    that `finalize` consumes exactly like batch-generated ones. Documents that
    fail validation are dropped (the retry-with-feedback loop is a live-path
    feature).
    """
    from indic_phi.generation import process_document
    from indic_phi.generation.data_designer import DD_META, DD_OUTPUT

    meta = json.loads((args.dd_dir / DD_META).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (args.dd_dir / DD_OUTPUT).read_text(encoding="utf-8").splitlines() if line]
    log.info("from-dd: %d documents from %s (model %s)",
             len(rows), args.dd_dir, meta["model"])

    personas = {}
    for lang in meta["languages"]:
        lang_cfg = config.languages()[lang]
        for p in get_personas(lang, lang_cfg["script"],
                              meta["personas_per_lang"], meta["seed"],
                              meta.get("persona_source", "wordlist")):
            personas[p.id] = p

    judge_client = None
    if not args.skip_judge:
        judge_client = mock_client("judge") if args.mock else ChatClient("judge")

    shards_dir = args.dd_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    generation_meta = {"backend": f"data_designer/{meta.get('backend', 'nim_hosted')}",
                       "model": meta["model"]}

    by_lang: dict[str, list[dict]] = {}
    for row in rows:
        by_lang.setdefault(row["language"], []).append(row)

    for lang, lang_rows in sorted(by_lang.items()):
        provenance: set[str] = set()
        records, rejected = [], {"missing": 0, "unknown": 0}
        for i, row in enumerate(lang_rows):
            record_id = f"{lang}dd-0000-{i:04d}"
            record, reason = process_document(
                personas[row["persona_id"]], row["doc_type"], row["document"],
                record_id, random.Random(f"{meta['seed']}:{record_id}"),
                provenance=provenance,
                generation={**generation_meta, "domain": row.get("domain")},
            )
            if record is not None:
                records.append(record)
            else:
                rejected["missing" if "missing" in reason else "unknown"] += 1

        funnel = {"generated_raw": len(records)}
        records = _screen_records(records, args, judge_client, funnel)

        shard_path = shards_dir / f"{lang}dd-0000.jsonl"
        tmp = shard_path.with_suffix(".jsonl.tmp")
        write_jsonl(records, tmp)
        (shards_dir / f"{lang}dd-0000.prov.txt").write_text(
            "\n".join(sorted(provenance)), encoding="utf-8")
        (shards_dir / f"{lang}dd-0000.meta.json").write_text(json.dumps({
            "source": "data_designer", "dd_documents": len(lang_rows),
            "rejected_placeholder": rejected, "funnel": funnel,
        }, indent=2), encoding="utf-8")
        tmp.rename(shard_path)
        log.info("[%s] %d dd documents -> %d records (%s)",
                 lang, len(lang_rows), len(records), funnel)

    log.info("next: uv run scripts/run_batch.py finalize --run-dir %s --out <release>",
             args.dd_dir)
    return 0


def cmd_finalize(args) -> int:
    shards_dir = args.run_dir / "shards"
    shard_files = sorted(shards_dir.glob("*-[0-9]*.jsonl"))
    if not shard_files:
        log.error("no completed shards under %s", shards_dir)
        return 1

    records = []
    provenance: set[str] = set()
    for path in shard_files:
        records.extend(read_jsonl(path))
        prov_path = shards_dir / (path.stem + ".prov.txt")
        if prov_path.exists():
            provenance.update(prov_path.read_text(encoding="utf-8").splitlines())
    log.info("finalize: %d records from %d shards", len(records), len(shard_files))

    funnel = {"shards_merged": len(records)}

    # Re-screen against the *current* quality gates: shards written before a
    # gate was tightened must meet the same bar as freshly generated ones.
    rescreened = []
    rescreen_drops: dict[str, int] = {}
    for r in records:
        sc = check_script(r.text, r.script)
        why = (None if sc.passed else f"script: {sc.reason}") or filter_reason(r)
        if why:
            rescreen_drops[why.split(" (")[0]] = rescreen_drops.get(why.split(" (")[0], 0) + 1
        else:
            rescreened.append(r)
    records = rescreened
    funnel["rescreen"] = len(records)
    if rescreen_drops:
        log.info("rescreen dropped: %s", rescreen_drops)

    records, dd_stats = dedup(records)
    funnel["dedup"] = len(records)
    log.info("dedup: %s", dd_stats)

    report = audit_records(records, provenance)
    records = drop_flagged(records, report)
    funnel["audit"] = len(records)
    log.info("audit: %s", report.summary())

    args.out.mkdir(parents=True, exist_ok=True)
    written = export_release(records, args.out)
    write_report(args.out / "quality_report.md", records, funnel, report.summary())
    (args.out / "run_meta.json").write_text(json.dumps({
        "run_dir": str(args.run_dir), "shards": len(shard_files),
        "funnel": funnel, "dedup": dd_stats, "written": written,
    }, indent=2), encoding="utf-8")
    log.info("wrote release to %s (records: %d)", args.out, len(records))
    return 0 if records else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="generate shards (resumable)")
    gen.add_argument("--run-dir", type=Path, default=Path("data/batch_v1"))
    gen.add_argument("--languages", nargs="*", default=None)
    gen.add_argument("--per-lang", type=int, default=None,
                     help="records per language (default: slice_target)")
    gen.add_argument("--shard-size", type=int, default=50)
    gen.add_argument("--mock", action="store_true")
    gen.add_argument("--skip-judge", action="store_true")
    gen.add_argument("--seed", type=int, default=None)
    gen.add_argument("--max-requests", type=int, default=None,
                     help="stop (resumably) after this many generator API calls; "
                          "checked between shards")
    gen.add_argument("--concurrency", type=int, default=8,
                     help="parallel API calls within a shard")
    gen.add_argument("--model", default=None,
                     help="restrict generator to one models.yaml route (e.g. "
                          "a free NVIDIA Build model while Sarvam lang-ID stays on)")
    gen.add_argument("--nemotron-personas", action="store_true",
                     help="seed personas from nvidia/Nemotron-Personas-India "
                          "(fetch cache first: python -m indic_phi.personas.nemotron)")
    gen.set_defaults(func=cmd_generate)

    fdd = sub.add_parser("from-dd", help="post-process NeMo Data Designer output into shards")
    fdd.add_argument("--dd-dir", type=Path, default=Path("data/dd_run"),
                     help="directory written by indic_phi.generation.data_designer")
    fdd.add_argument("--mock", action="store_true")
    fdd.add_argument("--skip-judge", action="store_true")
    fdd.add_argument("--concurrency", type=int, default=8)
    fdd.set_defaults(func=cmd_from_dd)

    fin = sub.add_parser("finalize", help="merge shards -> dedup -> audit -> release")
    fin.add_argument("--run-dir", type=Path, default=Path("data/batch_v1"))
    fin.add_argument("--out", type=Path, default=Path("data/release_v1"))
    fin.set_defaults(func=cmd_finalize)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config.load_dotenv()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
