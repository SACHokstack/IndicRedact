"""Prompt construction for placeholder-document generation.

The same prompts drive both the custom batch runner and the NeMo Data Designer
config (which wraps them as an LLM column), so orchestration choice never
changes generation behaviour.
"""

from __future__ import annotations

import random

from .. import config
from ..schema import Persona

PROMPT_VERSION = "gen-v2"  # v2: optional Nemotron persona background grounding

# clinical scenario seeds (English; the model writes in the target language)
SCENARIOS = [
    "type 2 diabetes follow-up with elevated HbA1c",
    "hypertension medication adjustment",
    "dengue fever with platelet monitoring",
    "tuberculosis DOTS follow-up visit",
    "antenatal checkup, second trimester",
    "fracture of the right radius after a fall",
    "acute gastroenteritis with dehydration",
    "asthma exacerbation, inhaler technique review",
    "hypothyroidism dose titration",
    "iron-deficiency anemia workup",
    "chest pain evaluation, ECG normal",
    "chronic kidney disease stage 3 review",
    "post-operative review after appendectomy",
    "seasonal viral fever with body ache",
    "knee osteoarthritis pain management",
]

_DOC_TYPE_STYLE = {
    "discharge_summary": "a hospital discharge summary with sections for diagnosis, hospital course, medications at discharge, and follow-up advice",
    "opd_prescription": "an outpatient (OPD) slip with brief complaint, vitals, diagnosis and a short prescription list",
    "asha_worker_note": "an informal home-visit note written by an ASHA community health worker, simple conversational register",
    "lab_report": "a laboratory report narrating test results with reference ranges",
    "telemedicine_transcript": "a telemedicine consultation transcript with alternating Doctor:/Patient: dialogue turns",
    "insurance_form": "a health-insurance claim form filled out in prose-like field: value lines",
    "referral_letter": "a referral letter from one physician to a specialist",
}


def choose_placeholders(doc_type: str, rng: random.Random) -> list[str]:
    dt = config.doc_types()[doc_type]
    optional = list(dt.get("optional", []))
    rng.shuffle(optional)
    n_opt = rng.randint(2, min(5, len(optional)))
    return list(dt["required"]) + optional[:n_opt]


def build_generator_messages(
    persona: Persona,
    doc_type: str,
    placeholders: list[str],
    rng: random.Random,
    feedback: str | None = None,
) -> list[dict]:
    lang_cfg = config.languages()[persona.language]
    taxonomy = config.taxonomy()
    dt = config.doc_types()[doc_type]

    is_code_switched = lang_cfg["tier"] == 4
    if is_code_switched:
        base = config.languages()[lang_cfg["base"]]
        language_instruction = (
            f"Write in {lang_cfg['name']}: colloquial {base['name']} in Latin script freely "
            f"code-switched with English medical and administrative terms, the way Indian "
            f"clinical staff actually type ({lang_cfg['name']} register)."
        )
    else:
        language_instruction = (
            f"Write ENTIRELY in {lang_cfg['name']} ({lang_cfg['native']}), "
            f"in {lang_cfg['script']} script. English is allowed only for drug names, "
            f"lab test abbreviations, and units."
        )

    placeholder_lines = "\n".join(
        f"  {{{{{p}}}}} — {taxonomy[p]['desc']}" for p in placeholders
    )

    system = (
        "You generate SYNTHETIC Indian clinical documents for training PII de-identification "
        "models. Documents must look authentic in structure and register, but every piece of "
        "personal data is represented by a typed placeholder that will be substituted later.\n"
        "Rules:\n"
        "1. Insert each REQUIRED placeholder at least once, exactly as written, e.g. {{PATIENT_NAME}}.\n"
        "2. Use ONLY placeholders from the provided list. Never invent new ones. Never write "
        "actual names, numbers, or IDs for personal data — always the placeholder.\n"
        "3. A placeholder may repeat where the document would naturally repeat it.\n"
        "4. Do not add explanations, headers, or markdown fences — output the document text only."
    )

    user = (
        f"Document type: {_DOC_TYPE_STYLE[doc_type]}.\n"
        f"Length: {dt['length_hint']}.\n"
        f"{language_instruction}\n\n"
        f"Patient context (for tone only — never write these values directly): "
        f"{persona.extra['gender_native']}, आयु/age band {persona.age // 10 * 10}s, "
        f"occupation {persona.occupation}, district {persona.district}.\n"
        + (f"Patient background (grounding only — never copy names or details "
           f"verbatim): {persona.extra['persona_context']}\n"
           if persona.extra.get("persona_context") else "")
        + f"Clinical scenario: {rng.choice(SCENARIOS)}.\n\n"
        f"Placeholders to weave in naturally:\n{placeholder_lines}\n"
    )
    if feedback:
        user += f"\nYour previous attempt was rejected: {feedback}\nRegenerate correctly."

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
