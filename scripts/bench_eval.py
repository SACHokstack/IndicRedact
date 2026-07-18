#!/usr/bin/env python3
"""Evaluate a detector (fine-tuned or zero-shot) on benchmark eval arms.

Documents are windowed exactly as in training and matched greedily per window
(exact + lenient boundaries). Label-level arms report per-category recall;
transfer arms (level=group) score at person/location/organization granularity.

    uv run scripts/bench_eval.py --family gliner \
        --model models/bench/gliner_indicphi \
        --arms data/bench/arms/test_indist.jsonl \
               data/bench/arms/test_xgen_nemotron.jsonl \
               data/bench/arms/transfer_naamapadam_hi.jsonl

Zero-shot baselines: pass the hub name, e.g. --model urchade/gliner_multi_pii-v1.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_phi.bench.data import read_arm, window_rows
from indic_phi.bench.labels import BENCH_LABELS
from indic_phi.bench.metrics import Accumulator

log = logging.getLogger("bench.eval")


class GlinerPredictor:
    def __init__(self, model: str, threshold: float):
        from gliner import GLiNER
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = GLiNER.from_pretrained(model).to(device)
        self.threshold = threshold

    def predict(self, text: str) -> list[dict]:
        return [{"start": p["start"], "end": p["end"], "label": p["label"]}
                for p in self.model.predict_entities(
                    text, BENCH_LABELS, threshold=self.threshold)]


class EncoderPredictor:
    def __init__(self, model: str, threshold: float):
        import torch
        from transformers import pipeline
        self.pipe = pipeline("token-classification", model=model,
                             aggregation_strategy="simple",
                             device=0 if torch.cuda.is_available() else -1)
        self.threshold = threshold

    def predict(self, text: str) -> list[dict]:
        return [{"start": int(p["start"]), "end": int(p["end"]),
                 "label": p["entity_group"].replace("_", " ")}
                for p in self.pipe(text) if p["score"] >= self.threshold]


class LlmPredictor:
    def __init__(self, model: str, threshold: float):
        import torch
        from transformers import AutoTokenizer
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if (Path(model) / "adapter_config.json").exists():
            from peft import AutoPeftModelForCausalLM
            self.model = AutoPeftModelForCausalLM.from_pretrained(
                model, torch_dtype=dtype, device_map="auto")
            base = json.loads((Path(model) / "adapter_config.json").read_text())[
                "base_model_name_or_path"]
            self.tokenizer = AutoTokenizer.from_pretrained(base)
        else:
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(
                model, torch_dtype=dtype, device_map="auto")
            self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model.eval()
        from indic_phi.bench.labels import LLM_SYSTEM
        self.system = LLM_SYSTEM

    def predict(self, text: str) -> list[dict]:
        import torch
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": text}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
            return_dict=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=1024,
                                      do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        reply = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)
        return self._parse(reply, text)

    @staticmethod
    def _parse(reply: str, text: str) -> list[dict]:
        start, end = reply.find("["), reply.rfind("]")
        if start < 0 or end <= start:
            return []
        try:
            items = json.loads(reply[start:end + 1])
        except json.JSONDecodeError:
            return []
        preds, cursor = [], 0
        for item in items:
            if not isinstance(item, dict):
                continue
            value, label = str(item.get("value", "")), str(item.get("label", ""))
            if not value or label not in BENCH_LABELS:
                continue
            # in-order first, then anywhere: tolerate out-of-order emissions
            pos = text.find(value, cursor)
            if pos < 0:
                pos = text.find(value)
            if pos < 0:
                continue
            preds.append({"start": pos, "end": pos + len(value), "label": label})
            cursor = max(cursor, pos + len(value))
        return preds


PREDICTORS = {"gliner": GlinerPredictor, "encoder": EncoderPredictor,
              "llm": LlmPredictor}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=list(PREDICTORS), required=True)
    parser.add_argument("--model", required=True,
                        help="fine-tuned model dir, or hub name for zero-shot")
    parser.add_argument("--arms", type=Path, nargs="+", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-docs", type=int, default=None,
                        help="cap per arm (smoke runs)")
    parser.add_argument("--out", type=Path, default=None,
                        help="report prefix (default: data/bench/reports/<model name>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    predictor = PREDICTORS[args.family](args.model, args.threshold)
    report: dict[str, dict] = {"model": args.model, "family": args.family,
                               "threshold": args.threshold, "arms": {}}

    for arm_path in args.arms:
        rows = read_arm(arm_path)
        if args.max_docs:
            rows = rows[: args.max_docs]
        acc = Accumulator()
        for n, row in enumerate(rows, 1):
            for window in window_rows(row):
                pred = predictor.predict(window["text"])
                gold = window["entities"]
                acc.add(gold, pred, level=row.get("level", "label"),
                        scopes=["ALL", f"lang:{row.get('language', '?')}"])
                if row.get("level", "label") == "label":
                    acc.add_label_recall(gold, pred)
            if n % 25 == 0:
                log.info("  %s: %d/%d docs", arm_path.stem, n, len(rows))
        metrics = acc.metrics()
        report["arms"][arm_path.stem] = metrics
        m = metrics.get("ALL", {}).get("lenient", {})
        log.info("%s: lenient P=%.3f R=%.3f F1=%.3f (gold %d)", arm_path.stem,
                 m.get("precision", 0), m.get("recall", 0), m.get("f1", 0),
                 m.get("gold", 0))

    name = Path(args.model).name.replace("/", "_")
    out = args.out or Path("data/bench/reports") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    lines = [f"# Benchmark eval — `{args.model}` ({args.family})", ""]
    for arm, metrics in report["arms"].items():
        lines += [f"## {arm}", "", "| Mode | Precision | Recall | F1 | Gold |",
                  "|---|---|---|---|---|"]
        for mode in ("exact", "lenient"):
            m = metrics.get("ALL", {}).get(mode)
            if m:
                lines.append(f"| {mode} | {m['precision']:.3f} | {m['recall']:.3f}"
                             f" | {m['f1']:.3f} | {m['gold']} |")
        label_keys = sorted(k for k in metrics if k.startswith("label:"))
        if label_keys:
            lines += ["", "| Category | Lenient recall | Gold |", "|---|---|---|"]
            for key in label_keys:
                m = metrics[key]["lenient"]
                lines.append(f"| {key[6:]} | {m['recall']:.3f} | {m['gold']} |")
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s and %s", out.with_suffix(".md"), out.with_suffix(".json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
