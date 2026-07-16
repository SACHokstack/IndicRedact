"""NeMo Data Designer bridge.

Exports the generation task as a Data Designer-compatible config: personas become
a seed dataset, the generator prompt becomes an LLM text column, and downstream
stages (substitution/verification/judge) run as post-processing on its output.
This keeps Data Designer as the orchestrator (hackathon NVIDIA-stack path) while
the custom batch runner (scripts/run_batch.py) remains a drop-in fallback using
identical prompts.

Usage:
    uv run python -m indic_phi.generation.data_designer --out data/dd_config
Then feed the emitted seed JSONL + column config to nemo-data-designer, and run
`scripts/run_batch.py --from-dd <output.jsonl>` to post-process its documents.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .. import config
from ..personas import sample_personas
from .prompts import PROMPT_VERSION, build_generator_messages, choose_placeholders


def build_seed_rows(languages: list[str], personas_per_lang: int, seed: int) -> list[dict]:
    """One seed row per (persona, doc_type) draw, carrying the fully built prompt."""
    rows = []
    plan = config.sampling_plan()
    rng = random.Random(seed)
    slice_types = list(config.doc_types(slice_only=True))
    for lang in languages:
        lang_cfg = config.languages()[lang]
        personas = sample_personas(lang, lang_cfg["script"], personas_per_lang, seed)
        docs_per = plan["docs_per_persona"]
        for persona in personas:
            for _ in range(rng.randint(docs_per["min"], docs_per["max"])):
                doc_type = rng.choice(slice_types)
                placeholders = choose_placeholders(doc_type, rng)
                messages = build_generator_messages(persona, doc_type, placeholders, rng)
                rows.append({
                    "persona_id": persona.id,
                    "language": lang,
                    "doc_type": doc_type,
                    "placeholders": placeholders,
                    "system_prompt": messages[0]["content"],
                    "user_prompt": messages[1]["content"],
                    "prompt_version": PROMPT_VERSION,
                })
    return rows


def emit(out_dir: Path, languages: list[str], personas_per_lang: int, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_seed_rows(languages, personas_per_lang, seed)
    with open(out_dir / "seed.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    generator_route = config.models()["roles"]["generator"]["routes"][0]
    column_config = {
        "seed_dataset": "seed.jsonl",
        "columns": [{
            "name": "document",
            "type": "llm-text",
            "model": generator_route["model"],
            "system_prompt": "{{system_prompt}}",
            "prompt": "{{user_prompt}}",
        }],
        "note": "run indic_phi post-processing (scripts/run_batch.py --from-dd) on the output",
    }
    with open(out_dir / "dd_column_config.json", "w", encoding="utf-8") as f:
        json.dump(column_config, f, indent=2)
    print(f"wrote {len(rows)} seed rows -> {out_dir}/seed.jsonl and dd_column_config.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/dd_config"))
    parser.add_argument("--languages", nargs="*", default=None)
    parser.add_argument("--personas-per-lang", type=int, default=25)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    plan = config.sampling_plan()
    langs = args.languages or list(config.languages(enabled_only=True))
    emit(args.out, langs, args.personas_per_lang, args.seed or plan["seed"])
