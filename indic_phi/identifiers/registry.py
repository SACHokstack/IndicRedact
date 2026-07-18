"""Maps every taxonomy category to a value generator.

Generators receive a GenContext (persona + rng + per-document memo) so that:
- persona-derived values (names, address, age...) are consistent across a document,
- paired values (admission <= discharge date) stay coherent,
- every generated value is logged for the leakage/provenance audit.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

from ..schema import Persona
from . import clinical, contact, national


@dataclass
class GenContext:
    persona: Persona
    rng: random.Random
    memo: dict[str, Any] = field(default_factory=dict)  # per-document state


def _dates(ctx: GenContext) -> tuple:
    if "adm_dis" not in ctx.memo:
        ctx.memo["adm_dis"] = clinical.generate_admission_discharge(ctx.rng)
    return ctx.memo["adm_dis"]


def _extra(ctx: GenContext, key: str) -> str:
    value = ctx.persona.extra.get(key)
    if value is None:
        raise KeyError(f"persona {ctx.persona.id} missing extra[{key!r}]")
    return str(value)


GENERATORS: dict[str, Callable[[GenContext], str]] = {
    # ---- Layer A: direct identifiers
    "AADHAAR": lambda c: national.generate_aadhaar(c.rng),
    "PAN": lambda c: national.generate_pan(c.rng, c.persona.surname_roman),
    "ABHA_NUMBER": lambda c: national.generate_abha_number(c.rng),
    "ABHA_ADDRESS": lambda c: national.generate_abha_address(c.rng, c.persona.name_roman),
    "UHID": lambda c: clinical.generate_uhid(c.rng),
    "EPIC": lambda c: national.generate_epic(c.rng),
    "RATION_CARD": lambda c: national.generate_ration_card(c.rng, c.persona.state_code),
    "DRIVING_LICENSE": lambda c: national.generate_driving_license(c.rng, c.persona.state_code),
    "PASSPORT": lambda c: national.generate_passport(c.rng),
    "EPFO_UAN": lambda c: national.generate_uan(c.rng),
    "MOBILE": lambda c: contact.generate_mobile(c.rng),
    "LANDLINE": lambda c: contact.generate_landline(c.rng),
    "EMAIL": lambda c: contact.generate_email(c.rng, c.persona.name_roman),
    "PATIENT_NAME": lambda c: c.persona.name_native,
    "DOB": lambda c: c.persona.dob,
    "PLACE_OF_BIRTH": lambda c: _extra(c, "place_of_birth"),
    "GENDER": lambda c: _extra(c, "gender_native"),
    # ---- Layer B: indirect identifiers
    "ADDRESS": lambda c: _extra(c, "address_native"),
    "DISTRICT": lambda c: c.persona.district,
    "STATE": lambda c: c.persona.state,
    "PIN_CODE": lambda c: c.persona.pin,
    "OCCUPATION": lambda c: c.persona.occupation,
    "EMPLOYER": lambda c: _extra(c, "employer"),
    "AGE": lambda c: str(c.persona.age),
    "RELIGION": lambda c: c.persona.religion,
    "CASTE_COMMUNITY": lambda c: c.rng.choice(["General", "OBC", "SC", "ST", "EWS"]),
    "IP_ADDRESS": lambda c: contact.generate_ip_address(c.rng),
    "DEVICE_ID": lambda c: contact.generate_device_id(c.rng),
    "VEHICLE_REG": lambda c: contact.generate_vehicle_reg(c.rng, c.persona.state_code),
    "LANGUAGE_SPOKEN": lambda c: _extra(c, "language_native"),
    "RELATIVE_NAME": lambda c: c.persona.relative_name,
    "RELATION": lambda c: c.persona.relative_relation,
    "BIOMETRIC_REF": lambda c: f"FP-{c.rng.randint(10**5, 10**7 - 1)}",
    "VILLAGE": lambda c: _extra(c, "village"),
    "GSTIN": lambda c: national.generate_gstin(c.rng, c.persona.state_code),
    # ---- Layer C: clinical PHI
    "MRN": lambda c: clinical.generate_mrn(c.rng),
    "HOSPITAL_NAME": lambda c: _extra(c, "hospital_name"),
    "PHYSICIAN_NAME": lambda c: _extra(c, "physician_name"),
    "ADMISSION_DATE": lambda c: clinical.format_date(_dates(c)[0], c.rng),
    "DISCHARGE_DATE": lambda c: clinical.format_date(_dates(c)[1], c.rng),
    "VISIT_DATE": lambda c: clinical.format_date(
        clinical.generate_admission_discharge(c.rng)[0], c.rng),
    "LAB_REPORT_ID": lambda c: clinical.generate_lab_report_id(c.rng),
    "PRESCRIPTION_ID": lambda c: clinical.generate_prescription_id(c.rng),
    "INSURANCE_POLICY_ID": lambda c: clinical.generate_insurance_policy_id(c.rng),
    "INSURANCE_CLAIM_ID": lambda c: clinical.generate_insurance_claim_id(c.rng),
    "WEB_URL": lambda c: contact.generate_web_url(c.rng),
    "BANK_ACCOUNT": lambda c: clinical.generate_bank_account(c.rng),
    "IFSC_CODE": lambda c: clinical.generate_ifsc(c.rng),
    "ASHA_WORKER_NAME": lambda c: _extra(c, "asha_worker_name"),
    "BED_NUMBER": lambda c: clinical.generate_bed_number(c.rng),
    "WARD_NUMBER": lambda c: clinical.generate_ward_number(c.rng),
    "ENCOUNTER_ID": lambda c: clinical.generate_encounter_id(c.rng),
    "APPOINTMENT_ID": lambda c: clinical.generate_appointment_id(c.rng),
}

VALIDATORS: dict[str, Callable[[str], bool]] = {
    "AADHAAR": national.validate_aadhaar,
    "PAN": national.validate_pan,
    "ABHA_NUMBER": national.validate_abha_number,
    "ABHA_ADDRESS": national.validate_abha_address,
    "UHID": clinical.validate_uhid,
    "EPIC": national.validate_epic,
    "RATION_CARD": national.validate_ration_card,
    "DRIVING_LICENSE": national.validate_driving_license,
    "PASSPORT": national.validate_passport,
    "EPFO_UAN": national.validate_uan,
    "MOBILE": contact.validate_mobile,
    "LANDLINE": contact.validate_landline,
    "EMAIL": contact.validate_email,
    "IP_ADDRESS": contact.validate_ip_address,
    "DEVICE_ID": contact.validate_device_id,
    "VEHICLE_REG": contact.validate_vehicle_reg,
    "WEB_URL": contact.validate_web_url,
    "MRN": clinical.validate_mrn,
    "LAB_REPORT_ID": clinical.validate_lab_report_id,
    "PRESCRIPTION_ID": clinical.validate_prescription_id,
    "INSURANCE_POLICY_ID": clinical.validate_insurance_policy_id,
    "INSURANCE_CLAIM_ID": clinical.validate_insurance_claim_id,
    "BANK_ACCOUNT": clinical.validate_bank_account,
    "IFSC_CODE": clinical.validate_ifsc,
    "DOB": clinical.validate_date,
    "ADMISSION_DATE": clinical.validate_date,
    "DISCHARGE_DATE": clinical.validate_date,
    "VISIT_DATE": clinical.validate_date,
    "GSTIN": national.validate_gstin,
    "BED_NUMBER": clinical.validate_bed_number,
    "WARD_NUMBER": clinical.validate_ward_number,
    "ENCOUNTER_ID": clinical.validate_encounter_id,
    "APPOINTMENT_ID": clinical.validate_appointment_id,
}


def generate_value(category: str, ctx: GenContext) -> str:
    try:
        gen = GENERATORS[category]
    except KeyError:
        raise KeyError(f"no generator registered for category {category!r}") from None
    value = gen(ctx)
    validator = VALIDATORS.get(category)
    if validator is not None and not validator(value):
        raise ValueError(f"generated invalid {category}: {value!r}")
    return value
