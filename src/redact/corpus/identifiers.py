"""Random but structurally valid identifiers for the corpus and the surrogate engine.

Each generator follows the real format of the identifier it imitates,
including check digits where the real scheme has one, so the rule engine's
checksum validation is exercised by the corpus rather than trivially bypassed.
"""

from __future__ import annotations

import random
import string

from redact.checksums import (
    dea_check_digit,
    gs1_check_digit,
    luhn_check_digit,
    npi_check_digit,
    verhoeff_check_digit,
    vin_check_digit,
)

UPPER = string.ascii_uppercase
_PLATE_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
_INDIAN_STATE_CODES = (
    "DL",
    "MH",
    "KA",
    "TN",
    "UP",
    "HR",
    "GJ",
    "RJ",
    "WB",
    "PB",
    "KL",
    "TS",
    "AP",
    "MP",
    "BR",
)
_VIN_CHARS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
_MBI_LETTERS = "ACDEFGHJKMNPQRTUVWXY"


def digits(rng: random.Random, n: int, first_nonzero: bool = False) -> str:
    first = rng.choice("123456789") if first_nonzero else rng.choice("0123456789")
    return first + "".join(rng.choice("0123456789") for _ in range(n - 1))


def aadhaar(rng: random.Random) -> str:
    """12 digits, first digit 2 to 9, Verhoeff check digit."""
    body = rng.choice("23456789") + digits(rng, 10)
    return body + verhoeff_check_digit(body)


def ssn(rng: random.Random) -> str:
    """US SSN with a valid area (not 000, 666 or 9xx), group and serial."""
    area = rng.choice([a for a in range(1, 900) if a != 666])
    return f"{area:03d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"


def mrn(rng: random.Random, hospital_code: str, year: int) -> tuple[str, str]:
    """Return (value, style). Styles: plain 8 digits, Luhn-checked MR number, hospital/year/serial."""
    style = rng.choice(("plain", "luhn", "slash", "uhid"))
    if style == "plain":
        return digits(rng, 8, first_nonzero=True), style
    if style == "luhn":
        body = digits(rng, 8, first_nonzero=True)
        return f"MR{body}{luhn_check_digit(body)}", style
    if style == "slash":
        return f"{hospital_code}/{year}/{digits(rng, 6)}", style
    return f"{year}{digits(rng, 6)}", style


def health_plan(rng: random.Random, origin: str) -> str:
    if origin == "indian":
        kind = rng.choice(("policy", "pmjay", "tpa"))
        if kind == "policy":
            return f"{rng.choice(('ABHI', 'SHAI', 'NIAC', 'ICLH', 'HDFC', 'BAJAJ'))}/{rng.randint(2015, 2025)}/{digits(rng, 8)}"
        if kind == "pmjay":
            return f"PMJAY-{rng.choice(_INDIAN_STATE_CODES)}-{digits(rng, 10, first_nonzero=True)}"
        return f"{rng.choice(('MDI', 'PHS', 'VHS', 'RGI'))}-{digits(rng, 7, first_nonzero=True)}"
    kind = rng.choice(("member", "bcbs", "mbi"))
    if kind == "member":
        return "".join(rng.choice(UPPER) for _ in range(3)) + digits(rng, 9)
    if kind == "bcbs":
        return f"{''.join(rng.choice(UPPER) for _ in range(3))}-{digits(rng, 3)}-{digits(rng, 3)}-{digits(rng, 3)}"
    c = _MBI_LETTERS
    an = c + "0123456789"
    return (
        f"{rng.choice('123456789')}{rng.choice(c)}{rng.choice(an)}{rng.choice('0123456789')}-"
        f"{rng.choice(c)}{rng.choice(an)}{rng.choice('0123456789')}-"
        f"{rng.choice(c)}{rng.choice(c)}{digits(rng, 2)}"
    )


def account(rng: random.Random) -> str:
    style = rng.choice(("digits", "bill"))
    if style == "digits":
        return "00" + digits(rng, 8, first_nonzero=True)
    return f"IP/{rng.randint(2015, 2025)}/{digits(rng, 6)}"


def clinician_license(rng: random.Random, origin: str) -> str:
    if origin == "indian":
        council = rng.choice(("DMC", "MMC", "KMC", "TNMC", "NMC", "PMC", "WBMC", "GMC", "RMC", "UPMC"))
        if rng.random() < 0.5:
            return f"{council}/R/{digits(rng, 5, first_nonzero=True)}"
        return f"{council}-{digits(rng, 5, first_nonzero=True)}"
    if rng.random() < 0.7:
        nine = rng.choice("12") + digits(rng, 8)
        return nine + npi_check_digit(nine)
    six = digits(rng, 6)
    return f"{rng.choice('ABFGMPRX')}{rng.choice(UPPER)}{six}{dea_check_digit(six)}"


def driving_licence(rng: random.Random, origin: str) -> str:
    if origin == "indian":
        return f"{rng.choice(_INDIAN_STATE_CODES)}-{digits(rng, 2)}{rng.randint(2000, 2023)}{digits(rng, 7)}"
    return f"{rng.choice('SDNMC')}{digits(rng, 8)}"


def vehicle_plate(rng: random.Random, origin: str) -> str:
    if origin == "indian":
        state = rng.choice(_INDIAN_STATE_CODES)
        series = "".join(rng.choice(_PLATE_LETTERS) for _ in range(rng.randint(1, 2)))
        sep = rng.choice((" ", "-", ""))
        return f"{state}{sep}{rng.randint(1, 14):02d}{sep}{series}{sep}{digits(rng, 4)}"
    return f"{''.join(rng.choice(_PLATE_LETTERS) for _ in range(3))}-{digits(rng, 4)}"


def vin(rng: random.Random) -> str:
    body = [rng.choice(_VIN_CHARS) for _ in range(17)]
    body[8] = "0"
    candidate = "".join(body)
    body[8] = vin_check_digit(candidate)
    return "".join(body)


def device_serial(rng: random.Random) -> str:
    style = rng.choice(("alpha", "dash", "numeric"))
    if style == "alpha":
        return "".join(rng.choice(UPPER) for _ in range(3)) + digits(rng, 6) + rng.choice(UPPER)
    if style == "dash":
        return f"{rng.choice(('PM', 'ICD', 'PMP', 'CGM', 'VAD'))}-{digits(rng, 4)}-{digits(rng, 4)}"
    return "SN" + digits(rng, 9, first_nonzero=True)


def udi(rng: random.Random) -> str:
    """GS1 UDI: (01) GTIN-14 with a valid check digit and (21) serial."""
    body = "0" + digits(rng, 12)
    gtin = body + gs1_check_digit(body)
    serial = "".join(rng.choice(UPPER + "0123456789") for _ in range(rng.randint(6, 10)))
    return f"(01){gtin}(21){serial}"


def ip_address(rng: random.Random) -> str:
    kind = rng.choice(("public", "private", "private"))
    if kind == "private":
        return rng.choice(
            (
                f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
                f"192.168.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
            )
        )
    return f"{rng.choice((103, 117, 49, 182, 203, 14, 27))}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def slug(name: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-").replace("--", "-")


def portal_url(rng: random.Random, hospital: str, origin: str) -> str:
    tld = "in" if origin == "indian" else "org"
    host = rng.choice(
        (
            f"portal.{slug(hospital)[:24].rstrip('-')}.{tld}",
            f"mychart.{slug(hospital)[:18].rstrip('-')}.{tld}",
        )
    )
    path = rng.choice((f"/p/{digits(rng, 7)}", f"/visit/{digits(rng, 6)}", f"/results?id={digits(rng, 8)}"))
    scheme = rng.choice(("https://", "https://", "http://", "www."))
    return f"{scheme}{host}{path}" if scheme != "www." else f"www.{host.split('.', 1)[1]}{path}"
