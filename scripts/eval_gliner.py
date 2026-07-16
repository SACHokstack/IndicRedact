#!/usr/bin/env python3
"""External validation: run an off-the-shelf PII detector (GLiNER) over an
Indic-PHI release and score its detections against our gold spans.

Precision = fraction of GLiNER predictions that hit a gold span.
Recall    = fraction of gold spans GLiNER finds (the headline gap number:
            existing detect-only English-centric models vs Indic clinical text).

Both exact-boundary and lenient (character-overlap) matching are reported,
per label, per language, and overall. Needs the eval extra:

    uv sync --extra eval
    uv run scripts/eval_gliner.py --release data/slice_v1
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indic_phi.export.writer import read_jsonl

log = logging.getLogger("eval_gliner")

DEFAULT_MODEL = "urchade/gliner_multi_pii-v1"
DEFAULT_THRESHOLD = 0.5

# taxonomy category -> natural-language GLiNER label. GLiNER is zero-shot over
# label strings; several categories intentionally share one detector label
# (a detector that flags a PAN as "government id number" still found the PII).
GLINER_LABELS: dict[str, str] = {
    "PATIENT_NAME": "person name",
    "PHYSICIAN_NAME": "doctor name",
    "RELATIVE_NAME": "person name",
    "AADHAAR": "national id number",
    "PAN": "tax id number",
    "ABHA_NUMBER": "health id number",
    "ABHA_ADDRESS": "health id",
    "UHID": "patient id number",
    "MRN": "medical record number",
    "EPIC": "voter id number",
    "RATION_CARD": "government id number",
    "DRIVING_LICENSE": "driver license number",
    "PASSPORT": "passport number",
    "EPFO_UAN": "government id number",
    "MOBILE": "phone number",
    "LANDLINE": "phone number",
    "EMAIL": "email address",
    "DOB": "date of birth",
    "PLACE_OF_BIRTH": "place of birth",
    "GENDER": "gender",
    "ADDRESS": "address",
    "DISTRICT": "city or district",
    "STATE": "state",
    "PIN_CODE": "postal code",
    "OCCUPATION": "occupation",
    "EMPLOYER": "organization name",
    "AGE": "age",
    "RELIGION": "religion",
    "CASTE_COMMUNITY": "social category",
    "IP_ADDRESS": "ip address",
    "DEVICE_ID": "device identifier",
    "VEHICLE_REG": "vehicle registration number",
    "LANGUAGE_SPOKEN": "language",
    "RELATION": "family relation",
    "BIOMETRIC_REF": "biometric identifier",
    "HOSPITAL_NAME": "hospital name",
    "ADMISSION_DATE": "date",
    "DISCHARGE_DATE": "date",
    "VISIT_DATE": "date",
    "LAB_REPORT_ID": "lab report number",
    "PRESCRIPTION_ID": "prescription number",
    "INSURANCE_POLICY_ID": "insurance policy number",
    "INSURANCE_CLAIM_ID": "insurance claim number",
    "WEB_URL": "url",
    "BANK_ACCOUNT": "bank account number",
    "IFSC_CODE": "bank code",
}


MAX_CHUNK_WORDS = 250  # stay under GLiNER's 384-token window


def _chunks(text: str) -> list[tuple[str, int]]:
    """Split on line boundaries into <=MAX_CHUNK_WORDS-word chunks, keeping
    each chunk's char offset so predictions map back to document positions."""
    chunks, buf, buf_words, buf_start, pos = [], [], 0, 0, 0
    for line in text.splitlines(keepends=True):
        words = len(line.split())
        if buf and buf_words + words > MAX_CHUNK_WORDS:
            chunks.append(("".join(buf), buf_start))
            buf, buf_words, buf_start = [], 0, pos
        buf.append(line)
        buf_words += words
        pos += len(line)
    if buf:
        chunks.append(("".join(buf), buf_start))
    return chunks or [(text, 0)]


def _overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _match(gold: list[dict], pred: list[dict], lenient: bool) -> tuple[int, int, int]:
    """Greedy 1:1 matching. Returns (true_positives, n_gold, n_pred).

    A prediction matches a gold span when boundaries agree (exact mode) or the
    spans overlap (lenient mode) AND the predicted label equals the gold's
    mapped GLiNER label. Date/person labels shared across categories match any
    gold span mapped to that same label.
    """
    used = [False] * len(pred)
    tp = 0
    for g in gold:
        for i, p in enumerate(pred):
            if used[i] or p["label"] != g["gliner_label"]:
                continue
            hit = (p["start"] == g["start"] and p["end"] == g["end"]) if not lenient \
                else _overlap(p["start"], p["end"], g["start"], g["end"])
            if hit:
                used[i] = True
                tp += 1
                break
    return tp, len(gold), len(pred)


def _prf(tp: int, n_gold: int, n_pred: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "gold": n_gold, "pred": n_pred}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("data/release"),
                        help="release dir containing indic_phi_*.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="report path (default: <release>/gliner_eval.md)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    records = []
    for path in sorted(args.release.glob("indic_phi_*.jsonl")):
        records.extend(read_jsonl(path))
    if not records:
        log.error("no indic_phi_*.jsonl records under %s", args.release)
        return 1
    if args.max_docs:
        records = records[: args.max_docs]
    log.info("evaluating %d records from %s", len(records), args.release)

    from gliner import GLiNER  # deferred: heavy import, needs --extra eval
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GLiNER.from_pretrained(args.model).to(device)
    labels = sorted(set(GLINER_LABELS.values()))
    log.info("model %s on %s, %d detector labels", args.model, device, len(labels))

    # accumulators: (scope_key, mode) -> [tp, gold, pred]
    acc: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for n, rec in enumerate(records, 1):
        gold = [{"start": e.start, "end": e.end, "label": e.label,
                 "gliner_label": GLINER_LABELS.get(e.label)}
                for e in rec.entities if e.label in GLINER_LABELS]
        pred = []
        for chunk, offset in _chunks(rec.text):
            for p in model.predict_entities(chunk, labels, threshold=args.threshold):
                pred.append({"start": p["start"] + offset, "end": p["end"] + offset,
                             "label": p["label"]})

        for mode, lenient in (("exact", False), ("lenient", True)):
            tp, ng, np_ = _match(gold, pred, lenient)
            for key in ("ALL", f"lang:{rec.language}"):
                a = acc[(key, mode)]
                a[0] += tp; a[1] += ng; a[2] += np_
            # per-label recall only (label-sliced precision is ill-defined
            # when several taxonomy categories share one detector label)
            for g in gold:
                acc[(f"label:{g['label']}", mode)][1] += 1
        # per-label lenient TPs for the category table
        used = [False] * len(pred)
        for g in gold:
            for i, p in enumerate(pred):
                if used[i] or p["label"] != g["gliner_label"]:
                    continue
                if _overlap(p["start"], p["end"], g["start"], g["end"]):
                    used[i] = True
                    acc[(f"label:{g['label']}", "lenient")][0] += 1
                    break
        if n % 50 == 0:
            log.info("  %d/%d docs", n, len(records))

    metrics = {}
    for (key, mode), (tp, ng, np_) in sorted(acc.items()):
        metrics.setdefault(key, {})[mode] = _prf(tp, ng, np_)

    out = args.out or args.release / "gliner_eval.md"
    if out.is_dir():
        out = out / "gliner_eval.md"
    lines = [
        "# GLiNER external validation",
        "",
        f"- **Model**: `{args.model}` (threshold {args.threshold}, device {device})",
        f"- **Records**: {len(records)} from `{args.release}`",
        "",
        "## Overall (can GLiNER find our gold PII spans?)",
        "",
        "| Mode | Precision | Recall | F1 | TP | Gold | Pred |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in ("exact", "lenient"):
        m = metrics["ALL"][mode]
        lines.append(f"| {mode} | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['f1']:.3f} | {m['tp']} | {m['gold']} | {m['pred']} |")
    lines += ["", "## Per language (lenient)", "",
              "| Language | Recall | F1 | Gold spans |", "|---|---|---|---|"]
    for key in sorted(k for k in metrics if k.startswith("lang:")):
        m = metrics[key]["lenient"]
        lines.append(f"| {key[5:]} | {m['recall']:.3f} | {m['f1']:.3f} | {m['gold']} |")
    lines += ["", "## Per PII category (lenient recall)", "",
              "| Category | Recall | Gold spans |", "|---|---|---|"]
    for key in sorted(k for k in metrics if k.startswith("label:")):
        m = metrics[key]["lenient"]
        lines.append(f"| {key[6:]} | {m['recall']:.3f} | {m['gold']} |")
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("wrote %s and %s", out, out.with_suffix(".json"))

    m = metrics["ALL"]["lenient"]
    log.info("headline: lenient recall %.3f, precision %.3f over %d gold spans",
             m["recall"], m["precision"], m["gold"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
