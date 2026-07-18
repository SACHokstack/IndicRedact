#!/usr/bin/env bash
# Indic-PHI benchmark — full H100 80G matrix. Run from the repo root on the
# cluster; everything below is resumable (each step writes its own dir, rerun
# skips nothing automatically — comment out completed blocks if interrupted).
#
#   git clone <repo> && cd IndicRedact
#   uv sync --extra bench
#   bash scripts/bench_h100.sh
#
# Expected wall time on one H100: ~1.5-3 h (dominated by the LLM arms).
# Local (2x RTX 3060) runs use the same scripts with --smoke or the smaller
# bases; see BENCHMARK.md.
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
ARMS=data/bench/arms
EVAL_ARMS="$ARMS/test_indist.jsonl $ARMS/test_xgen_nemotron.jsonl \
           $ARMS/test_xgen_sarvam.jsonl $ARMS/transfer_naamapadam_hi.jsonl \
           $ARMS/transfer_naamapadam_ta.jsonl $ARMS/transfer_naamapadam_or.jsonl"

# ---- 0. arms (needs the local releases synced to the cluster, or rebuild) --
uv run scripts/bench_prepare.py \
    --release data/release_slice_v1 \
    --xgen data/dd_nemotron_release data/dd_sarvam_release \
    --naamapadam hi ta or \
    --ai4privacy-max 8000

# ---- 1. zero-shot baselines ------------------------------------------------
uv run scripts/bench_eval.py --family gliner \
    --model urchade/gliner_multi_pii-v1 --arms $EVAL_ARMS \
    --out data/bench/reports/zeroshot_gliner
uv run scripts/bench_eval.py --family llm \
    --model Qwen/Qwen2.5-7B-Instruct --arms $EVAL_ARMS \
    --out data/bench/reports/zeroshot_llm

# ---- 2. fine-tune: indicphi arm, all families ------------------------------
uv run scripts/bench_train.py --family gliner \
    --train $ARMS/train_indicphi.jsonl --epochs 5
uv run scripts/bench_train.py --family encoder \
    --train $ARMS/train_indicphi.jsonl --epochs 10 --batch-size 16
uv run scripts/bench_train.py --family llm \
    --train $ARMS/train_indicphi.jsonl --epochs 3 --batch-size 4

# ---- 3. baseline-data arm: same budget of ai4privacy, strongest family -----
uv run scripts/bench_train.py --family gliner \
    --train $ARMS/train_ai4privacy.jsonl --epochs 5
# mix arm
uv run scripts/bench_train.py --family gliner \
    --train $ARMS/train_indicphi.jsonl $ARMS/train_ai4privacy.jsonl --epochs 5

# ---- 4. learning curve (gliner, indicphi arm) ------------------------------
for frac in 0.1 0.25 0.5; do
    uv run scripts/bench_train.py --family gliner \
        --train $ARMS/train_indicphi.jsonl --fraction $frac --epochs 5
done

# ---- 5. evaluate everything ------------------------------------------------
for model in models/bench/*/; do
    meta=$model/bench_meta.json
    [ -f "$meta" ] || continue
    family=$(uv run python -c "import json;print(json.load(open('$meta'))['family'])")
    uv run scripts/bench_eval.py --family "$family" --model "$model" \
        --arms $EVAL_ARMS \
        --out "data/bench/reports/$(basename "$model")"
done

echo "reports in data/bench/reports/"
