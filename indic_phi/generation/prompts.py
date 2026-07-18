"""Prompt construction for placeholder-document generation.

The same prompts drive both the custom batch runner and the NeMo Data Designer
config (which wraps them as an LLM column), so orchestration choice never
changes generation behaviour.
"""

from __future__ import annotations

import random

from .. import config
from ..schema import Persona

PROMPT_VERSION = "gen-v3"  # v3: clinical-domain axis; v2: persona background

# clinical scenario seeds by domain (English; the model writes in the target
# language). The domain is recorded in Record.generation for stratification.
DOMAINS: dict[str, list[str]] = {
    "general_medicine": [
        "type 2 diabetes follow-up with elevated HbA1c",
        "hypertension medication adjustment",
        "seasonal viral fever with body ache",
        "hypothyroidism dose titration",
        "iron-deficiency anemia workup",
        "chest pain evaluation, ECG normal",
        "asthma exacerbation, inhaler technique review",
        "dengue fever with platelet monitoring",
        "knee osteoarthritis pain management",
    ],
    "maternal_health": [
        "antenatal checkup, second trimester",
        "postnatal home visit on day 7, feeding assessment",
        "gestational diabetes screening after abnormal GCT",
        "anemia in pregnancy, iron-folic acid counselling",
        "high-risk pregnancy referral for pregnancy-induced hypertension",
    ],
    "tb_ncd": [
        "tuberculosis DOTS follow-up visit",
        "sputum-positive TB, treatment initiation and contact screening",
        "chronic kidney disease stage 3 review",
        "COPD review in a chronic smoker",
        "stroke follow-up with physiotherapy advice",
    ],
    "surgical": [
        "post-operative review after appendectomy",
        "fracture of the right radius after a fall",
        "laparoscopic cholecystectomy discharge after gallstone disease",
        "inguinal hernia repair, day-2 discharge",
        "cataract surgery, first post-operative day review",
    ],
    "paediatric": [
        "acute gastroenteritis with dehydration in a toddler",
        "febrile seizure evaluation in a young child",
        "immunization visit with mild fever afterwards",
        "neonatal jaundice under phototherapy",
        "childhood asthma, spacer technique counselling for parents",
    ],
    "oncology_chronic": [
        "chemotherapy cycle 3 follow-up for breast carcinoma",
        "suspected oral malignancy referral in a tobacco chewer",
        "palliative care visit for pain management",
        "thyroid nodule, FNAC result discussion",
        "post-mastectomy wound review and arm exercises",
    ],
    "psychiatry": [
        "depression follow-up, medication review",
        "anxiety with sleep disturbance, first consultation",
        "alcohol-use counselling visit with family member",
        "adolescent exam-stress counselling",
        "schizophrenia maintenance visit for depot injection",
    ],
}


def choose_domain(rng: random.Random) -> tuple[str, str]:
    """(domain, scenario) — domain uniform, then scenario within it."""
    domain = rng.choice(sorted(DOMAINS))
    return domain, rng.choice(DOMAINS[domain])

_DOC_TYPE_STYLE = {
    "discharge_summary": "a hospital discharge summary with sections for diagnosis, hospital course, medications at discharge, and follow-up advice",
    "opd_prescription": "an outpatient (OPD) slip with brief complaint, vitals, diagnosis and a short prescription list",
    "asha_worker_note": "an informal home-visit note written by an ASHA community health worker, simple conversational register",
    "lab_report": "a laboratory report narrating test results with reference ranges",
    "telemedicine_transcript": "a telemedicine consultation transcript with alternating Doctor:/Patient: dialogue turns",
    "insurance_form": "a health-insurance claim form filled out in prose-like field: value lines",
    "referral_letter": "a referral letter from one physician to a specialist",
}


def choose_placeholders(doc_type: str, rng: random.Random,
                        coverage: dict[str, int] | None = None) -> list[str]:
    """Required categories plus 3-7 optionals. With a `coverage` counter
    (maintained serially by the caller per shard/language), optionals are
    weighted 1/(1+seen) so rare categories surface — the benchmark showed
    uniform sampling leaves a third of the taxonomy unexercised."""
    dt = config.doc_types()[doc_type]
    optional = list(dt.get("optional", []))
    n_opt = min(rng.randint(3, 7), len(optional))
    if coverage is None:
        rng.shuffle(optional)
        chosen = optional[:n_opt]
    else:
        chosen = []
        for _ in range(n_opt):
            weights = [1.0 / (1 + coverage.get(c, 0)) for c in optional]
            pick = rng.choices(range(len(optional)), weights=weights)[0]
            chosen.append(optional.pop(pick))
        for cat in list(dt["required"]) + chosen:
            coverage[cat] = coverage.get(cat, 0) + 1
    return list(dt["required"]) + chosen


def build_generator_messages(
    persona: Persona,
    doc_type: str,
    placeholders: list[str],
    rng: random.Random,
    feedback: str | None = None,
    scenario: str | None = None,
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
        + f"Clinical scenario: {scenario or choose_domain(rng)[1]}.\n\n"
        f"Placeholders to weave in naturally:\n{placeholder_lines}\n"
    )
    if feedback:
        user += f"\nYour previous attempt was rejected: {feedback}\nRegenerate correctly."

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
