"""Shared label space for the fine-tuning benchmark.

Every model family trains and evaluates in one natural-language label space —
the same strings GLiNER takes as zero-shot prompts — so numbers are comparable
across families and training arms. Taxonomy categories map many-to-one into it
(a detector that flags a PAN as "tax id number" found the PII); external
datasets map their own schemas into the same space.

Transfer benchmarks (Naamapadam) only align at a coarser granularity, so
those arms are scored at *group* level: any person-family prediction counts
against a PER gold span.
"""

from __future__ import annotations

# taxonomy category -> natural-language bench label (shared with eval_gliner)
TAXONOMY_TO_BENCH: dict[str, str] = {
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
    "VILLAGE": "village",
    "GSTIN": "tax id number",
    "ASHA_WORKER_NAME": "health worker name",
    "BED_NUMBER": "bed number",
    "WARD_NUMBER": "ward number",
    "ENCOUNTER_ID": "patient id number",
    "APPOINTMENT_ID": "appointment number",
}

BENCH_LABELS: list[str] = sorted(set(TAXONOMY_TO_BENCH.values()))

# coarse groups for transfer arms whose gold labels are PER/LOC/ORG-grained
GROUPS: dict[str, set[str]] = {
    "person": {"person name", "doctor name", "health worker name"},
    "location": {"address", "city or district", "state", "postal code",
                 "place of birth", "village"},
    "organization": {"organization name", "hospital name"},
}

NAAMAPADAM_TO_GROUP = {"PER": "person", "LOC": "location", "ORG": "organization"}

# ai4privacy privacy_mask labels (uppercased, trailing digits stripped) ->
# bench label; None = deliberately out of scope for a clinical PII detector
AI4PRIVACY_TO_BENCH: dict[str, str | None] = {
    "GIVENNAME": "person name", "SURNAME": "person name",
    "FIRSTNAME": "person name", "LASTNAME": "person name",
    "MIDDLENAME": "person name", "FULLNAME": "person name", "NAME": "person name",
    "EMAIL": "email address",
    "TELEPHONENUM": "phone number", "PHONENUMBER": "phone number",
    "PHONE": "phone number", "PHONEIMEI": "device identifier",
    "DATEOFBIRTH": "date of birth", "DOB": "date of birth",
    "DATE": "date", "BOD": "date of birth",
    "CITY": "city or district", "STATE": "state", "COUNTRY": None,
    "STREET": "address", "STREETADDRESS": "address", "BUILDINGNUM": "address",
    "BUILDING": "address", "SECONDARYADDRESS": "address",
    "ZIPCODE": "postal code", "POSTCODE": "postal code",
    "PASSPORTNUM": "passport number", "PASSPORT": "passport number",
    "DRIVERLICENSENUM": "driver license number",
    "IDCARD": "national id number", "IDCARDNUM": "national id number",
    "NATIONALID": "national id number",
    "SOCIALNUM": "national id number", "SSN": "national id number",
    "TAXNUM": "tax id number", "VATNUM": "tax id number",
    "ACCOUNTNUM": "bank account number", "IBAN": "bank account number",
    "BIC": "bank code", "SWIFTBIC": "bank code",
    "GENDER": "gender", "SEX": "gender", "AGE": "age",
    "URL": "url", "IP": "ip address", "IPADDRESS": "ip address",
    "USERNAME": None, "PASSWORD": None, "TIME": None, "TITLE": None,
    "PREFIX": None, "CREDITCARDNUMBER": None, "CARDISSUER": None,
    "CREDITCARDCVV": None, "MASKEDNUMBER": None, "CURRENCY": None,
    "AMOUNT": None, "JOBTITLE": "occupation", "JOBAREA": None,
    "JOBTYPE": None, "COMPANYNAME": "organization name",
    "ORGANIZATION": "organization name",
    "MEDICALRECORDNUM": "medical record number",
    "HEALTHINSURANCENUM": "insurance policy number",
    "VEHICLEVIN": "vehicle registration number",
    "VEHICLEVRM": "vehicle registration number",
    "RELIGION": "religion", "LANGUAGE": "language",
}


# single source of the llm-family extraction prompt (train + eval must agree)
LLM_SYSTEM = (
    "You are a PII/PHI extraction engine for Indian clinical documents. "
    "Return a JSON array of {\"label\", \"value\"} objects covering every "
    "PII/PHI span in the document, in order of appearance. Use exactly these "
    "labels: " + ", ".join(BENCH_LABELS) + ". Return [] if there are none."
)


def to_group(bench_label: str) -> str | None:
    """Coarse group for a bench label, or None if ungrouped."""
    for group, members in GROUPS.items():
        if bench_label in members:
            return group
    return None


def normalize_ai4privacy(label: str) -> str | None:
    """Map an ai4privacy privacy_mask label to the bench space (None = skip)."""
    return AI4PRIVACY_TO_BENCH.get(label.upper().rstrip("0123456789_"))
