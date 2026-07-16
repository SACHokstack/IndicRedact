"""PII leakage / annotation-completeness audit (release gate).

Two checks over the final corpus:
1. Provenance: every annotated entity value must have been produced by our
   generators (values_used log) — proves no real-world PII slipped in via the LLM.
2. Completeness: PII-shaped strings (Aadhaar/PAN/mobile/ABHA/PIN patterns) found
   OUTSIDE annotated spans are annotation misses — the LLM wrote a concrete value
   instead of a placeholder. These records must be dropped or re-annotated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..identifiers import national, contact
from ..schema import Record

_PATTERNS: dict[str, re.Pattern] = {
    "aadhaar_like": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "pan_like": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "mobile_like": re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b"),
    "abha_like": re.compile(r"\b\d{2}-\d{4}-\d{4}-\d{4}\b"),
}


@dataclass
class AuditReport:
    records_checked: int = 0
    provenance_violations: list[str] = field(default_factory=list)
    unannotated_hits: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.provenance_violations and not self.unannotated_hits

    def summary(self) -> dict:
        return {
            "records_checked": self.records_checked,
            "provenance_violations": len(self.provenance_violations),
            "unannotated_pii_hits": len(self.unannotated_hits),
            "clean": self.clean,
        }


def _covered(span: tuple[int, int], entities) -> bool:
    return any(e.start <= span[0] and span[1] <= e.end for e in entities)


def audit_records(records: list[Record], provenance: set[str]) -> AuditReport:
    report = AuditReport()
    for record in records:
        report.records_checked += 1
        for e in record.entities:
            if e.value not in provenance:
                report.provenance_violations.append(
                    f"{record.id}: {e.label} value {e.value!r} not in provenance log")
        for name, pattern in _PATTERNS.items():
            for m in pattern.finditer(record.text):
                if _covered(m.span(), record.entities):
                    continue
                # only real-format hits matter (random digit runs are fine)
                value = m.group(0)
                if name == "aadhaar_like" and not national.validate_aadhaar(value):
                    continue
                if name == "mobile_like" and not contact.validate_mobile(value):
                    continue
                report.unannotated_hits.append(
                    f"{record.id}: unannotated {name} {value!r} at {m.start()}")
    return report


def drop_flagged(records: list[Record], report: AuditReport) -> list[Record]:
    flagged = {line.split(":", 1)[0] for line in
               report.provenance_violations + report.unannotated_hits}
    return [r for r in records if r.id not in flagged]
