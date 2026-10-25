"""Check-digit algorithms used by the rules (validation), the generator and the surrogates.

Validating a checksum turns a bare digit run into strong evidence: a random
12-digit string passes Verhoeff only one time in ten, so a labelled-format
match plus a valid check digit is worth a high confidence.
"""

from __future__ import annotations

import re

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def digits_only(value: str) -> str:
    return re.sub(r"\D", "", value)


def verhoeff_check_digit(number: str) -> str:
    """Check digit that makes ``number + digit`` Verhoeff valid (Aadhaar uses this)."""
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def verhoeff_valid(number: str) -> bool:
    number = digits_only(number)
    if not number:
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def luhn_check_digit(number: str) -> str:
    """Check digit that makes ``number + digit`` Luhn valid."""
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def luhn_valid(number: str) -> bool:
    number = digits_only(number)
    if len(number) < 2:
        return False
    return luhn_check_digit(number[:-1]) == number[-1]


def npi_valid(number: str) -> bool:
    """US National Provider Identifier: Luhn over the digits with the 80840 prefix."""
    number = digits_only(number)
    return len(number) == 10 and luhn_valid("80840" + number)


def npi_check_digit(nine: str) -> str:
    return luhn_check_digit("80840" + nine)


def gs1_check_digit(number: str) -> str:
    """GS1 mod-10 check digit for GTIN-14 (weights 3,1,3,... from the right)."""
    total = 0
    for i, ch in enumerate(reversed(number)):
        total += int(ch) * (3 if i % 2 == 0 else 1)
    return str((10 - total % 10) % 10)


def gs1_valid(number: str) -> bool:
    number = digits_only(number)
    return len(number) in (8, 12, 13, 14) and gs1_check_digit(number[:-1]) == number[-1]


_VIN_VALUES = dict(
    zip(
        "ABCDEFGHJKLMNPRSTUVWXYZ",
        (1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 7, 9, 2, 3, 4, 5, 6, 7, 8, 9),
        strict=True,
    )
)
_VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)


def vin_check_digit(vin: str) -> str:
    """Check character (position 9) for a 17-character VIN."""
    total = 0
    for ch, w in zip(vin.upper(), _VIN_WEIGHTS, strict=False):
        value = int(ch) if ch.isdigit() else _VIN_VALUES.get(ch)
        if value is None:
            return "?"
        total += value * w
    rem = total % 11
    return "X" if rem == 10 else str(rem)


def vin_valid(vin: str) -> bool:
    vin = vin.upper()
    if len(vin) != 17 or re.search(r"[IOQ]", vin):
        return False
    return vin_check_digit(vin) == vin[8]


def dea_valid(number: str) -> bool:
    """US DEA registration: 2 letters + 7 digits where the 7th digit is a weighted sum."""
    if not re.fullmatch(r"[A-Z]{2}\d{7}", number):
        return False
    d = [int(c) for c in number[2:]]
    total = (d[0] + d[2] + d[4]) + 2 * (d[1] + d[3] + d[5])
    return total % 10 == d[6]


def dea_check_digit(six: str) -> str:
    d = [int(c) for c in six]
    return str(((d[0] + d[2] + d[4]) + 2 * (d[1] + d[3] + d[5])) % 10)
