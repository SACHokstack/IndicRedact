"""Format-valid generators + validators for India-native identity documents.

All values are synthetic: randomly generated but structurally/checksum valid,
so downstream models learn real formats without any real person's identifier.
"""

from __future__ import annotations

import random
import re
import string

from . import verhoeff

# ---------------------------------------------------------------- Aadhaar

def generate_aadhaar(rng: random.Random, formatted: bool = True) -> str:
    """12 digits, first digit 2-9, last digit Verhoeff checksum."""
    body = str(rng.randint(2, 9)) + "".join(rng.choice(string.digits) for _ in range(10))
    number = body + verhoeff.checksum_digit(body)
    if formatted:
        return f"{number[:4]} {number[4:8]} {number[8:]}"
    return number


def validate_aadhaar(value: str) -> bool:
    digits = re.sub(r"[\s-]", "", value)
    return (
        len(digits) == 12
        and digits.isdigit()
        and digits[0] in "23456789"
        and verhoeff.validate(digits)
    )


# ---------------------------------------------------------------- PAN

# 4th character encodes holder type; patients are almost always 'P' (person)
_PAN_ENTITY_CODES = "P" * 8 + "H"  # weighted: person, occasionally HUF

def generate_pan(rng: random.Random, surname: str | None = None) -> str:
    """AAAPX1234A — 3 letters, entity code, surname initial, 4 digits, check letter."""
    prefix = "".join(rng.choice(string.ascii_uppercase) for _ in range(3))
    entity = rng.choice(_PAN_ENTITY_CODES)
    surname_initial = (surname[0].upper() if surname and surname[0].isalpha()
                       else rng.choice(string.ascii_uppercase))
    digits = "".join(rng.choice(string.digits) for _ in range(4))
    check = rng.choice(string.ascii_uppercase)
    return f"{prefix}{entity}{surname_initial}{digits}{check}"


def validate_pan(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", value))


# ---------------------------------------------------------------- ABHA

def generate_abha_number(rng: random.Random, formatted: bool = True) -> str:
    """14-digit ABHA health account number, grouped 2-4-4-4."""
    number = str(rng.randint(1, 9)) + "".join(rng.choice(string.digits) for _ in range(13))
    if formatted:
        return f"{number[:2]}-{number[2:6]}-{number[6:10]}-{number[10:]}"
    return number


def validate_abha_number(value: str) -> bool:
    digits = re.sub(r"[\s-]", "", value)
    return len(digits) == 14 and digits.isdigit() and digits[0] != "0"


def generate_abha_address(rng: random.Random, name_roman: str) -> str:
    """username@abdm style health address."""
    base = re.sub(r"[^a-z0-9]", "", name_roman.lower())[:12] or "user"
    suffix = rng.choice(["", str(rng.randint(1, 999)), f".{rng.randint(60, 99)}"])
    return f"{base}{suffix}@abdm"


def validate_abha_address(value: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9._]{3,30}@(abdm|sbx)", value))


# ---------------------------------------------------------------- Voter / DL / Passport / Ration / UAN

def generate_epic(rng: random.Random) -> str:
    """Voter ID: 3 letters + 7 digits."""
    return ("".join(rng.choice(string.ascii_uppercase) for _ in range(3))
            + "".join(rng.choice(string.digits) for _ in range(7)))


def validate_epic(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{3}\d{7}", value))


def generate_driving_license(rng: random.Random, state_code: str) -> str:
    """e.g. MH12 20190012345 — state, RTO code, issue year, 7-digit serial."""
    rto = f"{rng.randint(1, 52):02d}"
    year = rng.randint(2005, 2025)
    serial = f"{rng.randint(1, 9999999):07d}"
    sep = rng.choice([" ", ""])
    return f"{state_code}{rto}{sep}{year}{serial}"


def validate_driving_license(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2}\d{2}\s?\d{4}\d{7}", value))


def generate_passport(rng: random.Random) -> str:
    """1 letter + 7 digits."""
    letter = rng.choice("ABCDEFGHJKLMNPRSTUVWYZ")
    return letter + "".join(rng.choice(string.digits) for _ in range(7))


def validate_passport(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]\d{7}", value))


def generate_ration_card(rng: random.Random, state_code: str) -> str:
    return state_code + "".join(rng.choice(string.digits) for _ in range(10))


def validate_ration_card(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2}\d{10}", value))


def generate_uan(rng: random.Random) -> str:
    """EPFO Universal Account Number: 12 digits starting 1."""
    return "1" + "".join(rng.choice(string.digits) for _ in range(11))


def validate_uan(value: str) -> bool:
    return len(value) == 12 and value.isdigit() and value[0] == "1"


# ---------------------------------------------------------------- GSTIN

# GST numeric state codes (official) for our two-letter state codes
_GST_STATE_CODES = {
    "JK": "01", "HP": "02", "PB": "03", "CH": "04", "UK": "05", "HR": "06",
    "DL": "07", "RJ": "08", "UP": "09", "BR": "10", "SK": "11", "AR": "12",
    "NL": "13", "MN": "14", "MZ": "15", "TR": "16", "ML": "17", "AS": "18",
    "WB": "19", "JH": "20", "OD": "21", "CG": "22", "MP": "23", "GJ": "24",
    "DD": "26", "MH": "27", "KA": "29", "GA": "30", "LD": "31", "KL": "32",
    "TN": "33", "PY": "34", "AN": "35", "TS": "36", "AP": "37", "LA": "38",
}

_GSTIN_ALPHABET = string.digits + string.ascii_uppercase  # base-36 char values


def _gstin_check_char(body: str) -> str:
    """Official GSTIN checksum: base-36 values, alternating x1/x2 factors,
    sum of quotient+remainder, complement mod 36."""
    total = 0
    for i, ch in enumerate(body):
        product = _GSTIN_ALPHABET.index(ch) * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return _GSTIN_ALPHABET[(36 - total % 36) % 36]


def generate_gstin(rng: random.Random, state_code: str) -> str:
    """15 chars: GST state code + PAN + entity digit + 'Z' + check char."""
    numeric = _GST_STATE_CODES.get(state_code) or rng.choice(list(_GST_STATE_CODES.values()))
    body = numeric + generate_pan(rng) + str(rng.randint(1, 9)) + "Z"
    return body + _gstin_check_char(body)


def validate_gstin(value: str) -> bool:
    if not re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9]Z[0-9A-Z]", value):
        return False
    return value[14] == _gstin_check_char(value[:14])
