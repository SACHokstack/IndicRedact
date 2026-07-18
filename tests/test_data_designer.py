"""Data Designer path: process_document (shared post-LLM half), seed/config
construction (offline), and from-dd post-processing end-to-end with the mock."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from indic_phi import config
from indic_phi.export.writer import read_jsonl
from indic_phi.generation import mock, process_document
from indic_phi.generation.data_designer import (
    DD_META, DD_OUTPUT, DEFAULT_SKIP_MODELS, _flatten_text_only_content,
    build_designer_parts, build_seed_rows, generator_route,
)
from indic_phi.generation.prompts import build_generator_messages, choose_placeholders
from indic_phi.personas import sample_personas

ROOT = Path(__file__).resolve().parent.parent


def _mock_document(persona, doc_type: str, rng: random.Random) -> str:
    placeholders = choose_placeholders(doc_type, rng)
    messages = build_generator_messages(persona, doc_type, placeholders, rng)
    return mock.respond("generator", messages)


def test_process_document_builds_valid_record():
    persona = sample_personas("hi", "Deva", 1, seed=11)[0]
    rng = random.Random(7)
    text = _mock_document(persona, "opd_prescription", rng)
    record, reason = process_document(persona, "opd_prescription", text, "hi-t-1", rng)
    assert reason is None
    assert record.validate_spans() == []
    required = set(config.doc_types()["opd_prescription"]["required"])
    assert required <= {e.label for e in record.entities}


def test_process_document_rejects_missing_required():
    persona = sample_personas("hi", "Deva", 1, seed=11)[0]
    record, reason = process_document(
        persona, "opd_prescription", "बुखार की दवा दी गई।", "hi-t-2", random.Random(1))
    assert record is None
    assert "missing" in reason


def test_process_document_rejects_unclosed_braces():
    persona = sample_personas("hi", "Deva", 1, seed=11)[0]
    rng = random.Random(7)
    text = _mock_document(persona, "opd_prescription", rng) + "\n{{ अधूरा"
    record, reason = process_document(persona, "opd_prescription", text, "hi-t-3", rng)
    assert record is None
    assert "braces" in reason


def test_build_seed_rows_carry_prompts():
    rows = build_seed_rows(["hi"], personas_per_lang=2, seed=13)
    assert rows
    for row in rows:
        assert row["language"] == "hi"
        assert row["persona_id"].startswith("hi-")
        assert row["doc_type"] in config.doc_types()
        assert "{{" in row["user_prompt"]          # placeholder menu present
        assert "placeholder" in row["system_prompt"].lower()


def test_build_designer_parts_offline():
    rows = build_seed_rows(["hi"], personas_per_lang=1, seed=13)
    builder, provider = build_designer_parts(rows)
    assert provider.endpoint == config.models()["backends"]["nim_hosted"]["base_url"]
    assert provider.api_key == "NVIDIA_API_KEY"    # env var name, not a secret
    names = [c.name for c in builder.get_column_configs()]
    assert "document" in names


def test_model_selection_picks_route_backend():
    # --model sarvam-105b routes the DD column through the direct Sarvam backend
    rows = build_seed_rows(["hi"], personas_per_lang=1, seed=13)
    builder, provider = build_designer_parts(rows, model="sarvam-105b")
    assert provider.name == "sarvam"
    assert provider.endpoint == config.models()["backends"]["sarvam"]["base_url"]
    assert provider.api_key == "SARVAM_API_KEY"    # env var name, not a secret

    with pytest.raises(LookupError, match="no generator route"):
        generator_route(model="not-a-model")
    # explicit selection may pick any route; default stays free NVIDIA Build
    # and skips drift-prone sarvam-m
    assert generator_route(model="sarvamai/sarvam-m")["backend"] == "nim_hosted"
    default = generator_route()
    assert default["backend"] == "nim_hosted"
    assert default["model"] not in DEFAULT_SKIP_MODELS


def test_text_only_content_flattened_for_plain_string_endpoints():
    # Sarvam endpoints reject block-list content; the shim collapses
    # text-only block lists to plain strings at the OpenAI-adapter boundary
    from data_designer.engine.models.clients.adapters import openai_compatible as oc

    _flatten_text_only_content()
    _flatten_text_only_content()   # idempotent — no double wrapping
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "निर्देश"}]},
        {"role": "user", "content": [{"type": "text", "text": "प्रश्न"},
                                     {"type": "text", "text": "और"}]},
        {"role": "user", "content": "already plain"},
    ]
    out = oc.translate_openai_compatible_messages(
        messages, provider_name="sarvam", model_name="sarvam-105b")
    assert out[0]["content"] == "निर्देश"
    assert out[1]["content"] == "प्रश्न\nऔर"
    assert out[2]["content"] == "already plain"


def test_from_dd_postprocess_end_to_end(tmp_path):
    lang, script, seed, per_lang = "hi", "Deva", 21, 2
    personas = sample_personas(lang, script, per_lang, seed)
    rng = random.Random(seed)
    rows = [{
        "persona_id": p.id, "language": lang, "doc_type": "opd_prescription",
        "document": _mock_document(p, "opd_prescription", rng),
    } for p in personas]
    (tmp_path / DD_OUTPUT).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (tmp_path / DD_META).write_text(json.dumps({
        "seed": seed, "personas_per_lang": per_lang, "languages": [lang],
        "model": "mock", "prompt_version": "gen-v1", "records": len(rows),
    }), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_batch.py"), "from-dd",
         "--dd-dir", str(tmp_path), "--mock", "--skip-judge"],
        capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr

    shard = tmp_path / "shards" / f"{lang}dd-0000.jsonl"
    assert shard.exists()
    records = read_jsonl(shard)
    assert records
    for r in records:
        assert r.validate_spans() == []
        assert r.generation["backend"] == "data_designer/nim_hosted"
    prov = (tmp_path / "shards" / f"{lang}dd-0000.prov.txt").read_text(encoding="utf-8")
    assert prov.strip()
