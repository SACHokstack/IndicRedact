The deck (Indic-PHI_ India Agentic AI Open Hackathon Presentation.pptx) commits to a hackathon deliverable: a persona-grounded, span-annotated synthetic clinical PII/PHI dataset (~120k docs, 22 Indian languages + 4 code-switched variants, ~50-60 DPDP-aligned PII categories, format-valid Indian identifiers) built with the NVIDIA NeMo stack. The repo is currently empty — this plan turns the deck into a working prototype.

Decisions locked with user:
- Vertical slice first: full pipeline end-to-end on Hindi, Tamil, Odia, Hinglish (~200–500 docs), then scale.
- API access available: Sarvam AI, NVIDIA Build/NIM, Google Gemini. No xAI → Gemini replaces Grok as judge.
- Orchestration: NeMo Data Designer primary, custom Python + LiteLLM path as first-class fallback (shared prompts/schema so switching is config-only).
- Span strategy: template substitution — LLM emits typed placeholders ({{PATIENT_NAME}}, {{AADHAAR}}…), code substitutes deterministically generated format-valid values → char-exact spans by construction.

Architecture

personas → doc generation (placeholders) → substitution (+gold spans)
→ verification (script/langID/translit) → judge (rubric) → curation
(dedup/filter/audit) → export (HF dataset + card)

Every LLM-touching stage has a non-LLM or alternate-provider fallback. All LLM traffic goes through a LiteLLM router config so provider swaps never touch pipeline code.

Repo layout

IndicRedact/
├── pyproject.toml            # uv-managed, python 3.12
├── configs/
│   ├── taxonomy.yaml         # ~50-60 categories, 3 layers (deck slide 7)
│   ├── languages.yaml        # 22 langs + tiers + scripts + code-switch profiles
│   ├── doc_types.yaml        # 7 clinical doc types
│   └── models.yaml           # litellm router: sarvam / gemini / nvidia build
├── indic_phi/
│   ├── identifiers/          # deterministic generators + validators
│   ├── personas/             # sampler + LLM enrichment
│   ├── generation/           # prompts, Data Designer config builder, litellm client
│   ├── substitution/         # placeholder→value, span tracking
│   ├── verification/         # script check, lang ID, transliteration round-trip
│   ├── judge/                # rubric scoring (structured JSON)
│   ├── curation/             # dedup, heuristic filters, leakage audit, rebalance
│   └── export/               # JSONL shards → HF datasets + dataset card
├── scripts/                  # run_pilot.py, run_batch.py, eval_gliner.py
└── tests/                    # checksum, span-invariant, schema tests

Record schema (JSONL)

{id, language, script, tier, doc_type, persona_id, text, entities: [{start, end, label, value}], code_switch_profile, generation: {model, prompt_version, ts}, scores: {judge, verification}, split}

Invariant enforced by tests: text[start:end] == value for every entity; no residual {{ in text.

Milestones

M1 — Deterministic core (Day 1–2) (no API keys needed)

- Identifier engine (indic_phi/identifiers/): Aadhaar (Verhoeff checksum, first digit 2–9, formatted XXXX XXXX XXXX), PAN (structure + 4th-letter entity code), ABHA number (14-digit) + ABHA address, mobile (+91, 6–9 prefix), PIN (valid state ranges), UHID/MRN patterns, EPIC, DL, passport, ration card, EPFO/UAN, policy/claim/lab IDs, IFSC/account. Each: generate() + validate() + unit tests.
- Taxonomy (configs/taxonomy.yaml): every category → layer (A/B/C), placeholder token, generator binding, DPDP mapping.
- Substitution engine with span tracking + property tests.
- Names/addresses per language: seed word-lists (per-language given/family names, districts, hospital name patterns) — curated small lists for the slice, LLM-expanded later.

M2 — Personas v0 (Day 3)

- Programmatic sampler over: language→state/district priors, PIN directory (open govt data), age/gender/occupation distributions, name lists. Output: persona JSONL (~200 personas for the slice).
- Optional LLM enrichment (one-line clinical context per persona) via Gemini Flash.
- Fallback if sourcing distribution data stalls: fully LLM-generated personas (Nemotron-Personas pattern) with post-hoc distribution checks. Full Census-grounded Nemotron-Personas-India is a scale-phase artifact, not a slice blocker.

M3 — Generation path (Day 4–5)

- Prompt templates per (doc_type × language): instruct generation in target language with exact typed placeholders; 2 doc types first (discharge summary, OPD slip/prescription).
- LiteLLM router/proxy exposing one OpenAI-compatible endpoint over Sarvam → Gemini → NVIDIA Build (priority order per language; Gemini likely stronger for Tier-2/3).
- NeMo Data Designer config pointed at the proxy (it speaks OpenAI-compatible endpoints); custom async batch generator (run_batch.py) as the fallback path using the same prompt files.
- Placeholder validation: reject/retry docs with unknown or malformed placeholders (bounded retries, then drop + log).

M4 — Verify, judge, curate (Day 5–6)

- Script consistency: pure-Python Unicode-block checker (free, deterministic, first gate).
- Language ID: Sarvam API; fallback: AI4Bharat IndicLID / fastText locally.
- Transliteration round-trip (code-switched docs): Sarvam; fallback: ai4bharat-transliteration.
- Judge: Gemini Pro (replacing Grok) scoring the deck's 4-axis rubric (clinical plausibility, span correctness, format validity, DPDP category accuracy) as structured JSON, threshold filter; fallback: large Nemotron on NVIDIA Build.
- Curation: exact-hash + MinHash dedup (datasketch), heuristic filters (length, placeholder residue, script purity). Try NeMo Curator here for the NVIDIA-stack story; if its install/GPU (RAPIDS) footprint fights the 3060s, keep the lightweight path and note Curator for the scale run on cloud.
- Leakage audit: regex+checksum scan of final text; provenance check that every identifier value traces to our generator log.

M5 — Pilot + eval (Day 7) ← vertical slice done

- End-to-end run: ~200–500 docs across Hindi/Tamil/Odia/Hinglish, 2 doc types.
- External validation number: run GLiNER-PII (and optionally an OpenMed checkpoint) over the slice, report detection P/R against our gold spans — runs on a 3060, directly feeds the deck's benchmarking narrative.
- Human read-through of samples; iterate prompts.

M6 — Scale-out (Day 8–11)

- All 7 doc types, all 22 languages + 4 code-switch supplements, tiered targets (slide 9). Batch runner with shard checkpointing/resume, per-language budget caps, token/cost accounting.
- Persona pool expansion; per-tier model routing (Sarvam Tier-1, Gemini Tier-2/3 as quality dictates); generation_mode flag on Tier-3 docs (deck's own mitigation).
- Realistic scale note: hit rate/cost may cap output below 120k in the window — the tiered structure degrades gracefully (protect Tier-1 targets first, publish actuals honestly).

M7 — Release (Day 12–14)

- Rebalance to target distributions, final audit report, held-out code-switched eval set as separate artifact (deck's mitigation #4).
- HF dataset (CC BY 4.0), dataset card with taxonomy, methodology, leakage-audit summary, GLiNER benchmark numbers, demo notebook.

┌────────────────────┬───────────────────────┬────────────────────────────────────────────────────────────────────────────────┐
│       Stage        │        Primary        │                                    Fallback                                    │
├────────────────────┼───────────────────────┼────────────────────────────────────────────────────────────────────────────────┤
│ Orchestration      │ NeMo Data Designer    │ Custom async Python (same prompts)                                             │
├────────────────────┼───────────────────────┼────────────────────────────────────────────────────────────────────────────────┤
│ Generator          │ Sarvam API            │ Gemini Flash → NVIDIA Build Nemotron → local Qwen/Gemma via llama.cpp on 3060s │
├────────────────────┼───────────────────────┼────────────────────────────────────────────────────────────────────────────────┤
│ Judge              │ Gemini Pro            │ NVIDIA Build large model                                                       │
├────────────────────┼───────────────────────┼────────────────────────────────────────────────────────────────────────────────┤
│ Lang ID / translit │ Sarvam APIs           │ IndicLID / ai4bharat-transliteration (local)                                   │
├────────────────────┼───────────────────────┼────────────────────────────────────────────────────────────────────────────────┤
│ Dedup/filter       │ NeMo Curator          │ datasketch MinHash + own heuristics                                            │
├────────────────────┼───────────────────────┼────────────────────────────────────────────────────────────────────────────────┤
│ Spans              │ Template substitution │ Hybrid generate-then-string-match (for naturalness experiments)                │
└────────────────────┴───────────────────────┴────────────────────────────────────────────────────────────────────────────────┘

Verification

1. uv run pytest — checksum validity (Verhoeff etc.), span invariant (text[start:end]==value), schema round-trip.
2. uv run scripts/run_pilot.py --lang hi --n 20 — smoke the full pipeline on one language; inspect output JSONL manually.
3. Full slice run (M5) with per-stage pass-rate report (generation retries, verification rejects, judge filter rate).
4. uv run scripts/eval_gliner.py — GLiNER-PII P/R on the slice vs gold spans.
5. Leakage audit report: zero identifier values outside generator provenance log.