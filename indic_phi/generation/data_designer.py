"""NeMo Data Designer generation path (hackathon NVIDIA-stack orchestrator).

Data Designer replaces exactly one stage — "call the LLM to write a placeholder
document". Personas become a seed dataset whose rows carry our regular prompts
(built by prompts.py, the single source of truth shared with run_batch.py), and
a single LLM-text column writes the documents through NVIDIA Build. Everything
downstream — placeholder validation, substitution, gates, judge, finalize —
runs unchanged via `run_batch.py from-dd`.

    uv run python -m indic_phi.generation.data_designer --preview
    uv run python -m indic_phi.generation.data_designer --out data/dd_run \
        --languages hi --personas-per-lang 4 --num-records 12
    uv run scripts/run_batch.py from-dd --dd-dir data/dd_run
    uv run scripts/run_batch.py finalize --run-dir data/dd_run --out data/dd_release

Defaults to the free NVIDIA Build tier (NVIDIA_API_KEY); `--model sarvam-105b`
switches the DD column to the direct Sarvam backend (paid credits — DD makes
one request per document, so --num-records is the spend cap). Retry-with-
feedback is a live-loop feature; documents that fail validation here are
dropped by from-dd, not regenerated.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .. import config
from ..personas import get_personas
from .prompts import (
    PROMPT_VERSION, build_generator_messages, choose_domain, choose_placeholders,
)

MODEL_ALIAS = "indic-phi-generator"
DD_OUTPUT = "dd_output.jsonl"
DD_META = "dd_meta.json"


def build_seed_rows(languages: list[str], personas_per_lang: int, seed: int,
                    persona_source: str = "wordlist") -> list[dict]:
    """One seed row per (persona, doc_type) draw, carrying the fully built prompt."""
    rows = []
    plan = config.sampling_plan()
    rng = random.Random(seed)
    slice_types = list(config.doc_types(slice_only=True))
    for lang in languages:
        lang_cfg = config.languages()[lang]
        personas = get_personas(lang, lang_cfg["script"], personas_per_lang,
                                seed, persona_source)
        docs_per = plan["docs_per_persona"]
        coverage: dict[str, int] = {}  # per-language coverage steering
        for persona in personas:
            for _ in range(rng.randint(docs_per["min"], docs_per["max"])):
                doc_type = rng.choice(slice_types)
                placeholders = choose_placeholders(doc_type, rng, coverage)
                domain, scenario = choose_domain(rng)
                messages = build_generator_messages(persona, doc_type, placeholders,
                                                    rng, scenario=scenario)
                rows.append({
                    "persona_id": persona.id,
                    "language": lang,
                    "doc_type": doc_type,
                    "domain": domain,
                    "system_prompt": messages[0]["content"],
                    "user_prompt": messages[1]["content"],
                })
    return rows


# Excluded from *default* route selection only (sarvam-m drifts more than the
# alternatives — script impurity, bracket filler); still selectable via --model.
DEFAULT_SKIP_MODELS = {"sarvamai/sarvam-m"}


def generator_route(model: str | None = None) -> dict:
    """Generator route from configs/models.yaml.

    Default: first route on the free NVIDIA Build tier. With `model`, any
    generator route may be picked — e.g. sarvam-105b on the direct (paid,
    capped) Sarvam backend.
    """
    routes = config.models()["roles"]["generator"]["routes"]
    if model:
        for route in routes:
            if route["model"] == model:
                return route
        known = ", ".join(r["model"] for r in routes)
        raise LookupError(f"no generator route for model {model!r} (routes: {known})")
    for route in routes:
        if (route["backend"] == "nim_hosted"
                and route["model"] not in DEFAULT_SKIP_MODELS):
            return route
    raise LookupError("no nim_hosted generator route in configs/models.yaml")


def _flatten_text_only_content() -> None:
    """Data Designer serializes every chat message's content as a list of
    ChatML blocks; Sarvam endpoints (direct API and sarvamai/sarvam-m on
    NVIDIA Build) only accept plain-string content. A text-only block list is
    semantically the joined string, so flatten at the OpenAI-adapter boundary
    — the canonical format every OpenAI-compatible backend accepts."""
    from data_designer.engine.models.clients.adapters import openai_compatible as oc

    if getattr(oc.translate_openai_compatible_messages, "_indic_phi_flat", False):
        return
    original = oc.translate_openai_compatible_messages

    def flattened(messages, **kwargs):
        out = original(messages, **kwargs)
        for msg in out:
            content = msg.get("content")
            if (isinstance(content, list) and content
                    and all(isinstance(b, dict) and b.get("type") == "text"
                            for b in content)):
                msg["content"] = "\n".join(b.get("text", "") for b in content)
        return out

    flattened._indic_phi_flat = True
    oc.translate_openai_compatible_messages = flattened


def build_designer_parts(seed_rows: list[dict], model: str | None = None):
    """(config_builder, model_provider) for the document-generation column.

    The provider/model/params all come from configs/models.yaml, so the Data
    Designer path and the custom batch runner stay config-identical.
    """
    import data_designer.config as dd
    import pandas as pd

    _flatten_text_only_content()
    route = generator_route(model)
    backend = config.models()["backends"][route["backend"]]
    role = config.models()["roles"]["generator"]

    provider = dd.ModelProvider(
        name=route["backend"],
        endpoint=backend["base_url"],
        provider_type="openai",
        api_key=backend["api_key_env"],   # env var name, resolved by Data Designer
    )
    model_cfg = dd.ModelConfig(
        alias=MODEL_ALIAS,
        provider=route["backend"],
        model=route["model"],
        inference_parameters=dd.ChatCompletionInferenceParams(
            temperature=role.get("temperature", 0.85),
            max_tokens=role.get("max_tokens", 3072),
            extra_body=route.get("extra_body"),
        ),
    )

    builder = dd.DataDesignerConfigBuilder(model_configs=[model_cfg])
    builder.with_seed_dataset(dd.DataFrameSeedSource(df=pd.DataFrame(seed_rows)))
    # prompts are seed columns; Jinja renders once, so the {{PLACEHOLDER}}
    # tokens inside the prompt text pass through to the model verbatim
    builder.add_column(dd.LLMTextColumnConfig(
        name="document",
        model_alias=MODEL_ALIAS,
        system_prompt="{{ system_prompt }}",
        prompt="{{ user_prompt }}",
    ))
    return builder, provider


def run(out_dir: Path, languages: list[str], personas_per_lang: int, seed: int,
        num_records: int | None, preview: bool,
        persona_source: str = "wordlist", model: str | None = None) -> None:
    from data_designer.interface import DataDesigner

    rows = build_seed_rows(languages, personas_per_lang, seed, persona_source)
    builder, provider = build_designer_parts(rows, model)
    designer = DataDesigner(artifact_path=out_dir / "artifacts",
                            model_providers=[provider])

    if preview:
        results = designer.preview(config_builder=builder, num_records=2)
        results.display_sample_record()
        return

    n = min(num_records or len(rows), len(rows))
    results = designer.create(config_builder=builder, num_records=n,
                              dataset_name="indic_phi_dd")
    df = results.load_dataset()

    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["persona_id", "language", "doc_type", "domain", "document"]
    with open(out_dir / DD_OUTPUT, "w", encoding="utf-8") as f:
        for row in df[keep].to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    route = generator_route(model)
    (out_dir / DD_META).write_text(json.dumps({
        "seed": seed,
        "personas_per_lang": personas_per_lang,
        "languages": languages,
        "persona_source": persona_source,
        "backend": route["backend"],
        "model": route["model"],
        "prompt_version": PROMPT_VERSION,
        "records": len(df),
    }, indent=2), encoding="utf-8")
    print(f"wrote {len(df)} documents -> {out_dir / DD_OUTPUT}")
    print(f"next: uv run scripts/run_batch.py from-dd --dd-dir {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/dd_run"))
    parser.add_argument("--languages", nargs="*", default=None)
    parser.add_argument("--personas-per-lang", type=int, default=4)
    parser.add_argument("--num-records", type=int, default=None,
                        help="cap on documents (default: all seed rows)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--preview", action="store_true",
                        help="generate 2 sample records and print one")
    parser.add_argument("--nemotron-personas", action="store_true",
                        help="seed personas from nvidia/Nemotron-Personas-India "
                             "(fetch cache first: python -m indic_phi.personas.nemotron)")
    parser.add_argument("--model", default=None,
                        help="generator model from a models.yaml route (e.g. "
                             "sarvam-105b — paid Sarvam credits; one request "
                             "per document, so --num-records is the spend cap). "
                             "Default: first free NVIDIA Build route")
    args = parser.parse_args()
    config.load_dotenv()
    langs = args.languages or list(config.languages(enabled_only=True))
    run(args.out, langs, args.personas_per_lang,
        args.seed or config.sampling_plan()["seed"], args.num_records, args.preview,
        persona_source="nemotron" if args.nemotron_personas else "wordlist",
        model=args.model)
