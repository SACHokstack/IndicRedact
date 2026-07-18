#!/usr/bin/env python3
"""Fine-tune a PII detector on benchmark arms. Three families:

  gliner    span-based zero-shot detector (urchade/gliner_multi_pii-v1)
  encoder   BIO token classifier (default xlm-roberta-large)
  llm       LoRA SFT of an instruct LLM emitting JSON spans (Qwen2.5-7B)

H100-sized defaults; --smoke swaps in tiny bases + few steps to validate the
plumbing on a laptop GPU. --fraction subsamples the training arm for learning
curves. Multiple --train files form a mix arm.

    uv sync --extra bench
    uv run scripts/bench_train.py --family gliner \
        --train data/bench/arms/train_indicphi.jsonl
    uv run scripts/bench_train.py --family llm --fraction 0.25 ...
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_phi.bench.data import (
    char_span_to_token_span, read_arm, tokens_with_offsets, window_rows,
)
from indic_phi.bench.labels import BENCH_LABELS, LLM_SYSTEM

log = logging.getLogger("bench.train")

BASES = {
    "gliner": {"full": "urchade/gliner_multi_pii-v1",
               "smoke": "urchade/gliner_multi_pii-v1"},   # already small
    "encoder": {"full": "FacebookAI/xlm-roberta-large",
                "smoke": "distilbert/distilbert-base-multilingual-cased"},
    "llm": {"full": "Qwen/Qwen2.5-7B-Instruct",
            "smoke": "Qwen/Qwen2.5-0.5B-Instruct"},
}


def load_training_rows(paths: list[Path], fraction: float, seed: int) -> list[dict]:
    rows = [r for p in paths for r in read_arm(p)]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if fraction < 1.0:
        rows = rows[: max(1, int(len(rows) * fraction))]
    windowed = [w for r in rows for w in window_rows(r)]
    log.info("training rows: %d docs -> %d windows", len(rows), len(windowed))
    return windowed


def train_gliner(rows: list[dict], base: str, out: Path, args) -> None:
    from gliner import GLiNER
    from gliner.training import Trainer, TrainingArguments

    model = GLiNER.from_pretrained(base)
    # respect the model's hard limits: the label prompt + text must fit the
    # encoder's 512 subword positions (small word windows), spans wider than
    # max_width are unrepresentable, and >max_types labels/sample overflows
    # the type sampler
    samples = []
    for row in (w for r in rows for w in window_rows(r, max_tokens=140)):
        tokens = tokens_with_offsets(row["text"])
        ner, types = [], set()
        for e in sorted(row["entities"], key=lambda e: e["start"]):
            span = char_span_to_token_span(tokens, e["start"], e["end"])
            if not span or span[1] - span[0] + 1 > model.config.max_width:
                continue
            if e["label"] not in types and len(types) >= model.config.max_types - 5:
                continue
            types.add(e["label"])
            ner.append([span[0], span[1], e["label"]])
        if tokens:
            samples.append({"tokenized_text": [t for t, _, _ in tokens], "ner": ner})
    # the model knows its own collator variant (span vs token, uni vs bi)
    collator = model.data_collator_class(
        model.config, data_processor=model.data_processor, prepare_labels=True)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        learning_rate=5e-6, others_lr=1e-5,
        weight_decay=0.01, others_weight_decay=0.01,
        lr_scheduler_type="linear", warmup_ratio=0.1,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        save_strategy="no", report_to="none", dataloader_num_workers=0,
    )
    Trainer(model=model, args=targs, train_dataset=samples,
            data_collator=collator).train()
    model.save_pretrained(str(out))


def _bio_labels() -> list[str]:
    tags = ["O"]
    for label in BENCH_LABELS:
        slug = label.replace(" ", "_")
        tags += [f"B-{slug}", f"I-{slug}"]
    return tags


def train_encoder(rows: list[dict], base: str, out: Path, args) -> None:
    import torch
    from transformers import (
        AutoModelForTokenClassification, AutoTokenizer,
        DataCollatorForTokenClassification, Trainer, TrainingArguments,
    )

    tags = _bio_labels()
    tag2id = {t: i for i, t in enumerate(tags)}
    tokenizer = AutoTokenizer.from_pretrained(base)

    def encode(row: dict) -> dict:
        enc = tokenizer(row["text"], truncation=True, max_length=512,
                        return_offsets_mapping=True)
        labels = []
        for (s, e) in enc["offset_mapping"]:
            if e == s:  # special token
                labels.append(-100)
                continue
            tag = "O"
            for ent in row["entities"]:
                if s < ent["end"] and ent["start"] < e:
                    slug = ent["label"].replace(" ", "_")
                    tag = f"B-{slug}" if s <= ent["start"] else f"I-{slug}"
                    break
            labels.append(tag2id[tag])
        enc.pop("offset_mapping")
        enc["labels"] = labels
        return enc

    dataset = [encode(r) for r in rows]
    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(tags),
        id2label=dict(enumerate(tags)), label2id=tag2id)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        learning_rate=2e-5, num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        per_device_train_batch_size=args.batch_size,
        warmup_ratio=0.1, weight_decay=0.01,
        bf16=torch.cuda.is_available(),
        save_strategy="no", report_to="none", logging_steps=20,
    )
    Trainer(model=model, args=targs, train_dataset=dataset,
            data_collator=DataCollatorForTokenClassification(tokenizer)).train()
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))


def train_llm(rows: list[dict], base: str, out: Path, args) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    def to_messages(row: dict) -> dict:
        spans = [{"label": e["label"], "value": row["text"][e["start"]:e["end"]]}
                 for e in sorted(row["entities"], key=lambda e: e["start"])]
        return {"messages": [
            {"role": "system", "content": LLM_SYSTEM},
            {"role": "user", "content": row["text"]},
            {"role": "assistant",
             "content": json.dumps(spans, ensure_ascii=False)},
        ]}

    dataset = Dataset.from_list([to_messages(r) for r in rows])
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                             target_modules="all-linear", task_type="CAUSAL_LM")
    cfg = SFTConfig(
        output_dir=str(out),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=max(1, 8 // args.batch_size),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        learning_rate=2e-4, warmup_ratio=0.05,
        bf16=torch.cuda.is_available(),
        max_length=2048, save_strategy="no", report_to="none",
        logging_steps=10,
        model_init_kwargs={"torch_dtype": "bfloat16"}
        if torch.cuda.is_available() else None,
    )
    trainer = SFTTrainer(model=base, args=cfg, train_dataset=dataset,
                         peft_config=peft_config)
    trainer.train()
    trainer.save_model(str(out))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=list(BASES), required=True)
    parser.add_argument("--train", type=Path, nargs="+",
                        default=[Path("data/bench/arms/train_indicphi.jsonl")])
    parser.add_argument("--base", default=None,
                        help="override base checkpoint for the family")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="training-arm fraction (learning curves)")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="hard step cap (overrides epochs when set)")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--smoke", action="store_true",
                        help="tiny base + 8 steps: plumbing check on a laptop GPU")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # HF Trainer wraps the model in DataParallel when several GPUs are visible,
    # which corrupts GLiNER's prompt/span index tensors (CUDA indexSelect
    # asserts). One GPU is plenty at this scale; multi-GPU runs should launch
    # via accelerate/torchrun with CUDA_VISIBLE_DEVICES set explicitly.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    if args.smoke:
        args.max_steps = args.max_steps or 8
        args.batch_size = min(args.batch_size, 2)
    base = args.base or BASES[args.family]["smoke" if args.smoke else "full"]

    arm = "+".join(p.stem.removeprefix("train_") for p in args.train)
    suffix = f"-p{int(args.fraction * 100)}" if args.fraction < 1.0 else ""
    out = args.out or Path("models/bench") / f"{args.family}_{arm}{suffix}"
    out.mkdir(parents=True, exist_ok=True)

    rows = load_training_rows(args.train, args.fraction, args.seed)
    {"gliner": train_gliner, "encoder": train_encoder,
     "llm": train_llm}[args.family](rows, base, out, args)

    (out / "bench_meta.json").write_text(json.dumps({
        "family": args.family, "base": base,
        "train": [str(p) for p in args.train], "fraction": args.fraction,
        "windows": len(rows), "epochs": args.epochs,
        "max_steps": args.max_steps, "seed": args.seed, "smoke": args.smoke,
    }, indent=2), encoding="utf-8")
    log.info("saved %s model to %s", args.family, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
