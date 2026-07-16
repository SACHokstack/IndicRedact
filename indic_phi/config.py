"""Config loading helpers. All YAML configs live in configs/."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def taxonomy() -> dict:
    return load("taxonomy")["categories"]


def languages(enabled_only: bool = False) -> dict:
    langs = load("languages")["languages"]
    if enabled_only:
        return {k: v for k, v in langs.items() if v.get("enabled")}
    return langs


def doc_types(slice_only: bool = False) -> dict:
    dts = load("doc_types")["doc_types"]
    if slice_only:
        return {k: v for k, v in dts.items() if v.get("slice")}
    return dts


def models() -> dict:
    return load("models")


def sampling_plan() -> dict:
    return load("sampling_plan")


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (no external dependency)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))
