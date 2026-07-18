# Indic-PHI fine-tuning benchmark

Answers the only question that matters for synthetic data: **does training on
it teach a detector real Indic clinical PII?** Judge scores measure pipeline
health; this measures the product.

## Design

**Model families** (same label space, comparable numbers):

| Family | Base (H100) | Base (local 3060) |
|---|---|---|
| `gliner` | urchade/gliner_multi_pii-v1 | same (300M, fits) |
| `encoder` | FacebookAI/xlm-roberta-large | xlm-roberta-base |
| `llm` | Qwen/Qwen2.5-7B-Instruct + LoRA | Qwen2.5-0.5B (smoke only) |

**Training arms**: `zero-shot` (no training) · `indicphi` (our release) ·
`ai4privacy` (existing PII data, same budget) · `indicphi+ai4privacy` (mix).

**Eval arms** — orthogonal distances from the training distribution:

1. `test_indist` — held-out release split (weakest claim: same generator)
2. `test_xgen_*` — documents from a *different generator* through the same
   pipeline (Sarvam-105B vs nemotron-super-49b). If F1 holds, the model
   learned Indic clinical PII, not generator phrasing.
3. `transfer_naamapadam_*` — real human-written Indic text (hi/ta/or), scored
   at person/location/organization group level. The only non-synthetic ground.

**The headline figure**: ΔF1 (fine-tuned − zero-shot) on arms 2 and 3, plus
the learning curve (10/25/50/100% of training data) to show the data is not
saturated.

## Running

```bash
uv sync --extra bench
uv run scripts/bench_prepare.py --release data/release_slice_v1 \
    --xgen data/dd_nemotron_release data/dd_sarvam_release --naamapadam hi ta or
```

**H100 (full matrix, ~1.5-3 h)**: `bash scripts/bench_h100.sh` — self-contained
runbook, edit the top variables if paths differ on the cluster. Sync `data/`
to the cluster first (it is gitignored) or regenerate the arms there.

**Local (2x RTX 3060)**: one job per GPU, no DataParallel (it breaks GLiNER's
index tensors — bench_train pins to one device unless CUDA_VISIBLE_DEVICES
says otherwise):

```bash
CUDA_VISIBLE_DEVICES=0 uv run scripts/bench_train.py --family gliner \
    --train data/bench/arms/train_indicphi.jsonl --epochs 5 &
CUDA_VISIBLE_DEVICES=1 uv run scripts/bench_train.py --family encoder \
    --base FacebookAI/xlm-roberta-base \
    --train data/bench/arms/train_indicphi.jsonl --epochs 10
uv run scripts/bench_eval.py --family gliner \
    --model models/bench/gliner_indicphi --arms data/bench/arms/test_*.jsonl \
    data/bench/arms/transfer_*.jsonl
```

`--smoke` on any family = tiny base + 8 steps, validates plumbing anywhere.

Reports land in `data/bench/reports/<name>.md` (+ `.json`): per-arm P/R/F1
exact & lenient, per-category recall on label-level arms.

## Reading the results

- `test_indist` high, `xgen` low → model memorizes generator style: increase
  generator diversity (more models, more doc types), not data volume.
- `xgen` high, `naamapadam` low → synthetic register too clean for real text:
  add noise/typos/code-switching to generation.
- per-category recall gaps → under-covered categories in generation
  (`choose_placeholders` weights) — cross-check against the entity coverage
  numbers in the release quality report.
- learning curve flat by 50% → more of the same data won't help; add
  diversity axes instead (domains, doc types, languages).
