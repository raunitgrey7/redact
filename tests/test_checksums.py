"""Check-digit algorithms against published test vectors."""

import pytest

from redact import checksums as ck


def test_verhoeff_published_vector() -> None:
    assert ck.verhoeff_check_digit("236") == "3"
    assert ck.verhoeff_valid("2363")
    assert not ck.verhoeff_valid("2364")


def test_verhoeff_detects_transposition() -> None:
    assert ck.verhoeff_valid("4821 3390 7716".replace(" ", "")) == ck.verhoeff_valid("482133907716")
    body = "48213390771"
    valid = body + ck.verhoeff_check_digit(body)
    swapped = valid[:3] + valid[4] + valid[3] + valid[5:]
    assert ck.verhoeff_valid(valid) and not ck.verhoeff_valid(swapped)


def test_luhn_published_vector() -> None:
    assert ck.luhn_valid("79927398713")
    assert ck.luhn_check_digit("7992739871") == "3"
    assert not ck.luhn_valid("79927398710")


def test_npi_uses_80840_prefix() -> None:
    assert ck.npi_valid("1234567893")
    assert not ck.npi_valid("1234567890")
    assert ck.npi_check_digit("123456789") == "3"


def test_gs1_gtin14() -> None:
    body = "0064316900722"
    assert ck.gs1_check_digit(body) == "2"
    assert ck.gs1_valid(body + "2")
    assert not ck.gs1_valid(body + "3")


def test_vin_check_character() -> None:
    assert ck.vin_valid("1HGCM82633A004352")
    assert not ck.vin_valid("1HGCM82633A004353")
    assert not ck.vin_valid("1HGCM82633A00435I")


def test_dea_checksum() -> None:
    assert ck.dea_valid("AB1234563")
    assert not ck.dea_valid("AB1234564")
    assert ck.dea_check_digit("123456") == "3"


@pytest.mark.parametrize("value", ["", "a", "-"])
def test_luhn_rejects_too_short(value: str) -> None:
    assert not ck.luhn_valid(value)


def test_digits_only_strips_separators() -> None:
    assert ck.digits_only("+91 98765-43210") == "919876543210"
