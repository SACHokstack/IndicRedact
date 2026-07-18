"""Clinical and financial record identifiers + date generators."""

from __future__ import annotations

import random
import re
import string
from datetime import date, timedelta

_HOSPITAL_CODES = ["AIMS", "CHC", "GMH", "SVH", "KIMS", "MMC", "DH", "SDH", "PHC", "CGH"]

_INSURERS = ["NIA", "STAR", "HDFC", "ICICI", "LIC", "ORIENT", "UII", "CARE", "NIVA"]

_BANK_IFSC = ["SBIN", "HDFC", "ICIC", "PUNB", "UBIN", "KKBK", "BARB", "CNRB", "IDIB", "IOBA"]

_DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %b %Y"]


# ---------------------------------------------------------------- record IDs

def generate_uhid(rng: random.Random) -> str:
    style = rng.random()
    if style < 0.4:
        return f"{rng.choice(_HOSPITAL_CODES)}-{rng.randint(2015, 2026)}-{rng.randint(1, 999999):06d}"
    if style < 0.7:
        return f"{rng.choice(_HOSPITAL_CODES)}{rng.randint(100000, 9999999)}"
    return f"{rng.randint(10**7, 10**10 - 1)}"


def validate_uhid(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2,5}-\d{4}-\d{6}|[A-Z]{2,5}\d{6,7}|\d{8,10}", value))


def generate_mrn(rng: random.Random) -> str:
    return f"MRN{rng.choice(['-', '/', ''])}{rng.randint(10**5, 10**8 - 1)}"


def validate_mrn(value: str) -> bool:
    return bool(re.fullmatch(r"MRN[-/]?\d{6,8}", value))


def generate_lab_report_id(rng: random.Random) -> str:
    return f"LAB{rng.choice(['-', '/'])}{rng.randint(2020, 2026)}{rng.choice(['-', '/'])}{rng.randint(1, 99999):05d}"


def validate_lab_report_id(value: str) -> bool:
    return bool(re.fullmatch(r"LAB[-/]\d{4}[-/]\d{5}", value))


def generate_prescription_id(rng: random.Random) -> str:
    return f"RX{rng.randint(10**6, 10**9 - 1)}"


def validate_prescription_id(value: str) -> bool:
    return bool(re.fullmatch(r"RX\d{7,9}", value))


def generate_insurance_policy_id(rng: random.Random) -> str:
    insurer = rng.choice(_INSURERS)
    return f"{insurer}{rng.choice(['-', '/', ''])}{rng.randint(10**9, 10**12 - 1)}"


def validate_insurance_policy_id(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{3,6}[-/]?\d{10,12}", value))


def generate_insurance_claim_id(rng: random.Random) -> str:
    return f"CLM{rng.choice(['-', ''])}{rng.randint(10**7, 10**10 - 1)}"


def validate_insurance_claim_id(value: str) -> bool:
    return bool(re.fullmatch(r"CLM-?\d{8,10}", value))


# ---------------------------------------------------------------- financial

def generate_bank_account(rng: random.Random) -> str:
    length = rng.choice([11, 12, 13, 14, 15, 16])
    return str(rng.randint(1, 9)) + "".join(rng.choice(string.digits) for _ in range(length - 1))


def validate_bank_account(value: str) -> bool:
    return value.isdigit() and 9 <= len(value) <= 18


def generate_ifsc(rng: random.Random) -> str:
    branch = "".join(rng.choice(string.digits + string.ascii_uppercase[:6]) for _ in range(6))
    return f"{rng.choice(_BANK_IFSC)}0{branch}"


def validate_ifsc(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", value))


# ---------------------------------------------------------------- dates

def format_date(d: date, rng: random.Random) -> str:
    return d.strftime(rng.choice(_DATE_FORMATS))


def generate_admission_discharge(rng: random.Random) -> tuple[date, date]:
    """Admission within the last ~3 years; discharge 1-14 days later."""
    admission = date(2026, 6, 30) - timedelta(days=rng.randint(0, 1100))
    discharge = admission + timedelta(days=rng.randint(1, 14))
    return admission, discharge


def generate_dob(rng: random.Random, age: int) -> str:
    ref = date(2026, 1, 1)
    dob = ref - timedelta(days=age * 365 + rng.randint(0, 364))
    return dob.strftime(rng.choice(["%d/%m/%Y", "%d-%m-%Y"]))


def validate_date(value: str) -> bool:
    return bool(re.fullmatch(r"\d{1,2}[/.\-]\d{1,2}[/.\-]\d{4}|\d{1,2} [A-Za-z]{3} \d{4}", value))


def generate_bed_number(rng: random.Random) -> str:
    n = rng.randint(1, 60)
    return rng.choice([f"Bed {n}", f"Bed No. {n}", f"B-{n}"])


def validate_bed_number(value: str) -> bool:
    return bool(re.fullmatch(r"(Bed( No\.)? |B-)\d{1,2}", value))


def generate_ward_number(rng: random.Random) -> str:
    style = rng.randint(0, 2)
    if style == 0:
        return f"Ward {rng.randint(1, 12)}"
    if style == 1:
        return f"Ward {rng.choice('ABCDE')}"
    return f"ICU-{rng.randint(1, 4)}"


def validate_ward_number(value: str) -> bool:
    return bool(re.fullmatch(r"Ward ([1-9]\d?|[A-E])|ICU-[1-4]", value))


def generate_encounter_id(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"ENC-{rng.randint(2020, 2026)}-{rng.randint(1, 999999):06d}"
    return f"ENC{rng.randint(10**6, 10**7 - 1)}"


def validate_encounter_id(value: str) -> bool:
    return bool(re.fullmatch(r"ENC(-\d{4}-\d{6}|\d{7})", value))


def generate_appointment_id(rng: random.Random) -> str:
    year, serial = rng.randint(2024, 2026), rng.randint(1, 99999)
    return rng.choice([f"APT-{year}-{serial:05d}", f"OPD/{year}/{serial:05d}"])


def validate_appointment_id(value: str) -> bool:
    return bool(re.fullmatch(r"(APT-\d{4}-|OPD/\d{4}/)\d{5}", value))
