"""Core record schema for the Indic-PHI dataset.

Invariant: for every entity, record.text[start:end] == value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Entity:
    start: int
    end: int
    label: str          # taxonomy category, e.g. AADHAAR
    value: str          # exact surface form in text


@dataclass
class Persona:
    id: str
    language: str       # ISO-ish code from configs/languages.yaml (hi, ta, or, hinglish, ...)
    script: str         # Deva, Taml, Orya, Latn, ...
    state: str
    state_code: str     # MH, TN, OD, ...
    district: str
    pin: str
    gender: str         # M | F
    age: int
    dob: str            # dd/mm/yyyy
    name_native: str    # name in document script
    name_roman: str
    surname_roman: str
    relative_name: str  # father/spouse name in native script
    relative_relation: str
    occupation: str     # in native script
    religion: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Record:
    id: str
    language: str
    script: str
    tier: int
    doc_type: str
    persona_id: str
    text: str
    entities: list[Entity]
    code_switch_profile: str | None = None   # e.g. "hinglish", None for monolingual
    generation: dict[str, Any] = field(default_factory=dict)  # model, prompt_version, ts
    scores: dict[str, Any] = field(default_factory=dict)      # judge + verification results
    split: str = "train"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Record":
        d = dict(d)
        d["entities"] = [Entity(**e) for e in d.get("entities", [])]
        return cls(**d)

    def validate_spans(self) -> list[str]:
        """Return list of span-invariant violations (empty == valid)."""
        errors = []
        for i, e in enumerate(self.entities):
            if self.text[e.start:e.end] != e.value:
                errors.append(
                    f"entity[{i}] {e.label}: text[{e.start}:{e.end}]="
                    f"{self.text[e.start:e.end]!r} != value {e.value!r}"
                )
        if "{{" in self.text or "}}" in self.text:
            errors.append("residual placeholder braces in text")
        return errors
