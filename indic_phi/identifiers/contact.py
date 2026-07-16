"""Contact, technical, and vehicle identifiers."""

from __future__ import annotations

import random
import re
import string

_EMAIL_DOMAINS = ["gmail.com", "yahoo.co.in", "yahoo.com", "outlook.com",
                  "rediffmail.com", "hotmail.com"]

# Common STD codes (metro + regional)
_STD_CODES = ["011", "022", "033", "044", "040", "080", "020", "0674", "0431",
              "0522", "0512", "0651", "0755", "0141", "0361"]


def generate_mobile(rng: random.Random) -> str:
    digits = rng.choice("6789") + "".join(rng.choice(string.digits) for _ in range(9))
    style = rng.random()
    if style < 0.4:
        return f"+91 {digits}"
    if style < 0.6:
        return f"+91-{digits[:5]} {digits[5:]}"
    if style < 0.85:
        return digits
    return f"{digits[:5]} {digits[5:]}"


def validate_mobile(value: str) -> bool:
    digits = re.sub(r"[+\s-]", "", value)
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    return len(digits) == 10 and digits.isdigit() and digits[0] in "6789"


def generate_landline(rng: random.Random) -> str:
    std = rng.choice(_STD_CODES)
    number = "".join(rng.choice(string.digits) for _ in range(11 - len(std)))
    return f"{std}-{number}"


def validate_landline(value: str) -> bool:
    return bool(re.fullmatch(r"0\d{2,4}-\d{6,8}", value))


def generate_email(rng: random.Random, name_roman: str) -> str:
    base = re.sub(r"[^a-z0-9]", "", name_roman.lower())[:14] or "user"
    sep = rng.choice(["", ".", "_"])
    suffix = rng.choice(["", str(rng.randint(1, 99)), str(rng.randint(1970, 2005))])
    return f"{base}{sep}{suffix}@{rng.choice(_EMAIL_DOMAINS)}".replace(f"{sep}@", "@")


def validate_email(value: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", value))


def generate_ip_address(rng: random.Random) -> str:
    if rng.random() < 0.5:  # private ranges (hospital LANs)
        return f"192.168.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


def validate_ip_address(value: str) -> bool:
    parts = value.split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)


def _luhn_digit(number: str) -> str:
    total = 0
    for i, d in enumerate(reversed(number)):
        n = int(d)
        if i % 2 == 0:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return str((10 - total % 10) % 10)


def generate_device_id(rng: random.Random) -> str:
    """IMEI: 14 digits + Luhn check digit."""
    body = "".join(rng.choice(string.digits) for _ in range(14))
    return body + _luhn_digit(body)


def validate_device_id(value: str) -> bool:
    return len(value) == 15 and value.isdigit() and value[-1] == _luhn_digit(value[:-1])


def generate_vehicle_reg(rng: random.Random, state_code: str) -> str:
    rto = f"{rng.randint(1, 52):02d}"
    series = "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(1, 2)))
    number = f"{rng.randint(1, 9999):04d}"
    sep = rng.choice([" ", "-", ""])
    return sep.join([state_code, rto, series, number]) if sep else f"{state_code}{rto}{series}{number}"


def validate_vehicle_reg(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2}[\s-]?\d{2}[\s-]?[A-Z]{1,2}[\s-]?\d{4}", value))


def generate_web_url(rng: random.Random) -> str:
    slug = rng.choice(["portal", "reports", "opd", "labs", "records", "appointments"])
    domain = rng.choice(["cityhospital", "carehealth", "medplus", "arogya", "swasthya",
                         "lifecare", "healthfirst"])
    tld = rng.choice([".in", ".co.in", ".org.in", ".com"])
    return f"https://{domain}{tld}/{slug}/{rng.randint(1000, 999999)}"


def validate_web_url(value: str) -> bool:
    return bool(re.fullmatch(r"https?://[a-z0-9.-]+\.[a-z.]{2,}/\S*", value))
