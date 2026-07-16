# Indic-PHI

Persona-grounded, span-annotated **synthetic clinical PII/PHI dataset generator**
for 22 Indian languages + code-switched variants (Hinglish, Tanglish, …),
aligned to DPDP 2023 identifiability categories, with format-valid Indian
identifiers (Aadhaar/Verhoeff, PAN, ABHA, UHID, EPIC, …).

**Span guarantee**: the generator LLM writes documents with typed placeholders
(`{{PATIENT_NAME}}`, `{{AADHAAR}}`, …); deterministic code substitutes
format-valid values, so every entity annotation satisfies
`text[start:end] == value` by construction — no LLM offset errors.

## Pipeline

```
personas → LLM doc generation (placeholders) → substitution (+gold spans)
→ script check → lang-ID → heuristic filters → dedup (exact + MinHash)
→ LLM judge (4-axis rubric) → leakage audit → JSONL + Parquet + quality report
```

Every LLM stage is routed through `configs/models.yaml` (all backends are
OpenAI-compatible): NVIDIA Build/NIM → Sarvam → Gemini fall-through, plus
local NIM / vLLM / llama.cpp endpoints and an offline `mock` backend.

## Quickstart

```bash
uv sync                          # core deps
uv run pytest                    # 147 tests: checksums, span invariants, stages

# offline smoke (no API keys — mock backend):
uv run scripts/run_pilot.py --mock --languages hi ta or hinglish --n-docs 25 --out data/smoke4

# real vertical slice (hi/ta/or/hinglish, ~500 docs):
cp .env.example .env             # add at least one generator key
uv run scripts/run_pilot.py --out data/slice_v1
```

## External validation (two arms)

**Detector arm — GLiNER** (the "existing detect-only models" baseline):

```bash
uv sync --extra eval
uv run scripts/eval_gliner.py --release data/slice_v1
```

**Generative arm — GDR** (Generative Data Refinement, arXiv:2509.08653):
prompt an LLM to rewrite documents PII-free; score span-edit recall and
over-edit rate against gold spans. `--prompt paper` is the paper's zero-shot
prompt; `--prompt indic` names India-specific identifier types.

```bash
uv run scripts/eval_gdr.py --release data/slice_v1 --prompt indic
uv run scripts/eval_gdr.py --release data/smoke4 --mock   # offline harness check
```

On mock smoke data, GLiNER (`urchade/gliner_multi_pii-v1`) already shows the
gap the dataset targets: **0.29 overall recall**, **0.00 on every India-native
identifier** (Aadhaar, ABHA, UHID, PIN, policy/claim IDs) and ~0.005 on
native-script patient names, vs 0.52 on Latin-script Hinglish. Real-slice
numbers land after the API run.

## Layout

- `configs/` — taxonomy (46 PII categories, 3 DPDP layers), 22+4 languages
  with tier targets, 7 doc types, model routing, sampling plan
- `indic_phi/identifiers/` — deterministic generate/validate for Indian IDs
- `indic_phi/{personas,generation,substitution,verification,judge,curation,export}/`
  — pipeline stages (see `scripts/run_pilot.py` for the wiring)
- `indic_phi/refinement/` — GDR rewriter (baseline + future SLM contract)
- `data/` — run outputs (JSONL train/val/test, Parquet, quality report,
  eval reports)

## License

Dataset releases: CC BY 4.0 (interoperable with NVIDIA Nemotron-PII). Fully
synthetic — no real personal data is used at any stage.
