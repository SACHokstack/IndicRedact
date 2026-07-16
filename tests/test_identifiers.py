import random

import pytest

from indic_phi.identifiers import verhoeff
from indic_phi.identifiers import clinical, contact, national

RNG_SEEDS = range(50)


def test_verhoeff_known_vectors():
    # 236 -> check digit 3 (classic Verhoeff test vector)
    assert verhoeff.checksum_digit("236") == "3"
    assert verhoeff.validate("2363")
    assert not verhoeff.validate("2364")


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_aadhaar_roundtrip(seed):
    rng = random.Random(seed)
    value = national.generate_aadhaar(rng)
    assert national.validate_aadhaar(value), value
    digits = value.replace(" ", "")
    assert len(digits) == 12 and digits[0] in "23456789"
    # corrupting any digit must break the checksum
    corrupted = digits[:-1] + str((int(digits[-1]) + 1) % 10)
    assert not national.validate_aadhaar(corrupted)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_generators_validate(seed):
    rng = random.Random(seed)
    cases = [
        (national.generate_pan(rng, "Sharma"), national.validate_pan),
        (national.generate_abha_number(rng), national.validate_abha_number),
        (national.generate_abha_address(rng, "Ramesh Kumar"), national.validate_abha_address),
        (national.generate_epic(rng), national.validate_epic),
        (national.generate_driving_license(rng, "MH"), national.validate_driving_license),
        (national.generate_passport(rng), national.validate_passport),
        (national.generate_ration_card(rng, "OD"), national.validate_ration_card),
        (national.generate_uan(rng), national.validate_uan),
        (contact.generate_mobile(rng), contact.validate_mobile),
        (contact.generate_landline(rng), contact.validate_landline),
        (contact.generate_email(rng, "Priya Patel"), contact.validate_email),
        (contact.generate_ip_address(rng), contact.validate_ip_address),
        (contact.generate_device_id(rng), contact.validate_device_id),
        (contact.generate_vehicle_reg(rng, "TN"), contact.validate_vehicle_reg),
        (contact.generate_web_url(rng), contact.validate_web_url),
        (clinical.generate_uhid(rng), clinical.validate_uhid),
        (clinical.generate_mrn(rng), clinical.validate_mrn),
        (clinical.generate_lab_report_id(rng), clinical.validate_lab_report_id),
        (clinical.generate_prescription_id(rng), clinical.validate_prescription_id),
        (clinical.generate_insurance_policy_id(rng), clinical.validate_insurance_policy_id),
        (clinical.generate_insurance_claim_id(rng), clinical.validate_insurance_claim_id),
        (clinical.generate_bank_account(rng), clinical.validate_bank_account),
        (clinical.generate_ifsc(rng), clinical.validate_ifsc),
    ]
    for value, validator in cases:
        assert validator(value), f"{validator.__name__} rejected {value!r}"


def test_pan_surname_initial():
    rng = random.Random(1)
    pan = national.generate_pan(rng, surname="Sharma")
    assert pan[4] == "S"


def test_admission_before_discharge():
    for seed in RNG_SEEDS:
        rng = random.Random(seed)
        adm, dis = clinical.generate_admission_discharge(rng)
        assert adm < dis
