"""Patients, relatives, clinicians and encounters for the synthetic corpus.

Field distributions are chosen to look like Indian and US hospital records:
Indian patients carry Aadhaar numbers, PIN codes and +91 phones; Western
patients carry SSNs, ZIP codes and US phones. Twenty percent of patients are
over 89 so the age category has enough support to be measured.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

from redact.corpus import identifiers as ids
from redact.lexicon import City, Lexicon

_INDIAN_EMAIL_DOMAINS = ("gmail.com", "yahoo.co.in", "rediffmail.com", "outlook.com", "hotmail.com")
_WESTERN_EMAIL_DOMAINS = ("gmail.com", "yahoo.com", "outlook.com", "icloud.com", "comcast.net", "aol.com")
_SPECIALTIES = (
    "Internal Medicine",
    "Cardiology",
    "General Surgery",
    "Pulmonology",
    "Neurology",
    "Nephrology",
    "Orthopaedics",
    "Geriatrics",
    "Emergency Medicine",
    "Radiology",
    "Endocrinology",
    "Gastroenterology",
)
_RELATIONS_M = ("son", "brother", "husband", "father", "nephew", "grandson")
_RELATIONS_F = ("daughter", "sister", "wife", "mother", "niece", "granddaughter")


@dataclass(frozen=True, slots=True)
class Person:
    first: str
    last: str
    sex: str
    origin: str
    middle: str | None = None

    @property
    def full(self) -> str:
        return f"{self.first} {self.middle} {self.last}" if self.middle else f"{self.first} {self.last}"

    @property
    def short(self) -> str:
        return f"{self.first} {self.last}"

    @property
    def formal(self) -> str:
        return f"{self.last}, {self.first}"

    @property
    def initials(self) -> str:
        mid = f" {self.middle[0]}." if self.middle else ""
        return f"{self.first[0]}.{mid} {self.last}"

    @property
    def honorific(self) -> str:
        if self.origin == "indian":
            return "Mr" if self.sex == "M" else "Mrs"
        return "Mr" if self.sex == "M" else "Ms"

    @property
    def pronouns(self) -> tuple[str, str, str]:
        return ("he", "his", "him") if self.sex == "M" else ("she", "her", "her")


@dataclass(frozen=True, slots=True)
class Phone:
    """Canonical digits plus the renderings a note may use."""

    digits: str
    origin: str
    landline: bool = False

    def render(self, rng: random.Random) -> str:
        d = self.digits
        if self.origin == "indian":
            if self.landline:
                std, num = d[:3], d[3:]
                return rng.choice(
                    (
                        f"0{std}-{num[:4]} {num[4:]}",
                        f"0{std} {num}",
                        f"+91 {std} {num[:4]} {num[4:]}",
                        f"0{std}-{num}",
                    )
                )
            return rng.choice(
                (f"+91 {d[:5]} {d[5:]}", f"+91-{d[:5]}-{d[5:]}", f"+91{d}", f"{d[:5]} {d[5:]}", d, f"0{d}")
            )
        a, b, c = d[:3], d[3:6], d[6:]
        return rng.choice(
            (
                f"({a}) {b}-{c}",
                f"{a}-{b}-{c}",
                f"{a}.{b}.{c}",
                f"+1 {a} {b} {c}",
                f"+1-{a}-{b}-{c}",
                f"{a} {b} {c}",
            )
        )


@dataclass(frozen=True, slots=True)
class Address:
    line1: str
    city: City
    origin: str

    def one_line(self, rng: random.Random) -> str:
        c, r, p = self.city.name, self.city.region, self.postal(rng)
        if self.origin == "indian":
            return rng.choice(
                (
                    f"{self.line1}, {c} {p}",
                    f"{self.line1}, {c} - {p}",
                    f"{self.line1}, {c}, {r} {p}",
                    f"{self.line1}, {c}",
                )
            )
        return rng.choice(
            (f"{self.line1}, {c}, {r} {p}", f"{self.line1}, {c} {r} {p}", f"{self.line1}, {c}, {r}")
        )

    def two_lines(self, rng: random.Random) -> str:
        c, r, p = self.city.name, self.city.region, self.postal(rng)
        if self.origin == "indian":
            return f"{self.line1}\n{c} - {p}, {r}"
        return f"{self.line1}\n{c}, {r} {p}"

    def postal(self, rng: random.Random) -> str:
        suffix_len = 3 if self.origin == "indian" else 2
        rng_local = random.Random(f"{self.line1}|{self.city.name}")
        del rng
        return self.city.postal_prefix + "".join(rng_local.choice("0123456789") for _ in range(suffix_len))


@dataclass(slots=True)
class Patient:
    pid: str
    person: Person
    age: int
    dob: date
    phone: Phone
    alt_phone: Phone
    email: str
    address: Address
    national_id: str
    mrn: str
    mrn_style: str
    health_plan: str
    account: str
    driving_licence: str
    vehicle: str
    vin: str
    relatives: list[tuple[str, Person, int]] = field(default_factory=list)

    @property
    def origin(self) -> str:
        return self.person.origin


@dataclass(frozen=True, slots=True)
class Clinician:
    person: Person
    specialty: str
    licence: str
    phone: Phone
    email: str

    @property
    def name(self) -> str:
        return f"Dr. {self.person.short}"


@dataclass(frozen=True, slots=True)
class Encounter:
    hospital: str
    hospital_code: str
    admission: date
    discharge: date
    imaging: date
    procedure: date
    follow_up: date
    event: date
    attending: Clinician
    consultant: Clinician
    radiologist: Clinician
    device_serial: str
    udi: str
    ip: str
    url: str


def make_person(rng: random.Random, lex: Lexicon, split: str, origin: str, sex: str | None = None) -> Person:
    sex = sex or rng.choice("MF")
    first = rng.choice(lex.first_pool(split, origin))
    last = rng.choice(lex.last_pool(split, origin))
    middle = rng.choice(lex.first_pool(split, origin)) if rng.random() < 0.25 else None
    return Person(first, last, sex, origin, middle)


def make_phone(rng: random.Random, origin: str, landline: bool = False) -> Phone:
    if origin == "indian":
        if landline:
            return Phone(
                rng.choice(("11", "22", "80", "44", "40", "33", "20", "79")).rjust(3, "0")[:3]
                + ids.digits(rng, 8, True),
                origin,
                True,
            )
        return Phone(rng.choice("6789") + ids.digits(rng, 9), origin)
    area = rng.choice(
        ("617", "212", "312", "713", "415", "206", "305", "404", "602", "215", "503", "857", "646")
    )
    return Phone(area + rng.choice("23456789") + ids.digits(rng, 2) + ids.digits(rng, 4), origin)


def make_email(rng: random.Random, person: Person, clinician: bool = False) -> str:
    f, last = person.first.lower().replace("'", ""), person.last.lower().replace("'", "")
    if clinician:
        return (
            rng.choice((f"{f}.{last}", f"dr.{last}", f"{f[0]}{last}"))
            + "@"
            + rng.choice(("hospital-mail.org", "medcentre.in", "clinic.net", "healthmail.com"))
        )
    domains = _INDIAN_EMAIL_DOMAINS if person.origin == "indian" else _WESTERN_EMAIL_DOMAINS
    local = rng.choice(
        (
            f"{f}.{last}",
            f"{f}_{last}{rng.randint(1, 99)}",
            f"{f[0]}{last}{rng.randint(1960, 2005)}",
            f"{f}{rng.randint(1, 999)}",
        )
    )
    return f"{local}@{rng.choice(domains)}"


def make_address(rng: random.Random, lex: Lexicon, origin: str) -> Address:
    city = rng.choice(lex.cities[origin])
    if origin == "indian":
        street = rng.choice(lex.streets["indian"])
        house = rng.choice(
            (
                f"{rng.randint(1, 450)}",
                f"{rng.randint(1, 120)}-{rng.choice('ABCD')}",
                f"H.No. {rng.randint(1, 999)}",
                f"Flat {rng.randint(101, 1204)}, {rng.choice(('Shanti', 'Ganga', 'Sai', 'Krishna', 'Ashiana', 'Pearl'))} {rng.choice(('Apartments', 'Residency', 'Heights', 'Towers'))}",
            )
        )
        line1 = f"{house}, {street}"
    else:
        street = f"{rng.randint(1, 9800)} {rng.choice(lex.streets['western'])} {rng.choice(('Street', 'St', 'Avenue', 'Ave', 'Road', 'Rd', 'Lane', 'Drive', 'Dr', 'Boulevard', 'Court', 'Way', 'Place'))}"
        line1 = street + (
            f", Apt {rng.randint(1, 48)}{rng.choice(('', 'B', 'C'))}" if rng.random() < 0.35 else ""
        )
    return Address(line1, city, origin)


def sample_age(rng: random.Random) -> int:
    """20 percent of patients are over 89; the rest are spread 18 to 89 with an older skew."""
    if rng.random() < 0.20:
        return rng.randint(90, 104)
    return min(89, max(18, int(rng.triangular(18, 89, 72))))


def make_relatives(
    rng: random.Random, lex: Lexicon, split: str, patient: Person
) -> list[tuple[str, Person, int]]:
    out: list[tuple[str, Person, int]] = []
    for _ in range(rng.randint(1, 3)):
        sex = rng.choice("MF")
        relation = rng.choice(_RELATIONS_M if sex == "M" else _RELATIONS_F)
        rel = make_person(rng, lex, split, patient.origin, sex)
        if relation in {"son", "daughter", "husband", "wife", "brother", "sister"} and rng.random() < 0.7:
            rel = Person(rel.first, patient.last, sex, patient.origin)
        out.append((relation, rel, rng.randint(19, 89)))
    return out


def make_patient(
    rng: random.Random, lex: Lexicon, split: str, index: int, admission: date, hospital_code: str, origin: str
) -> Patient:
    person = make_person(rng, lex, split, origin)
    age = sample_age(rng)
    dob = admission - timedelta(days=age * 365 + rng.randint(0, 364))
    mrn_value, mrn_style = ids.mrn(rng, hospital_code, admission.year)
    return Patient(
        pid=f"P{index:05d}",
        person=person,
        age=age,
        dob=dob,
        phone=make_phone(rng, origin),
        alt_phone=make_phone(rng, origin, landline=origin == "indian" and rng.random() < 0.5),
        email=make_email(rng, person),
        address=make_address(rng, lex, origin),
        national_id=ids.aadhaar(rng) if origin == "indian" else ids.ssn(rng),
        mrn=mrn_value,
        mrn_style=mrn_style,
        health_plan=ids.health_plan(rng, origin),
        account=ids.account(rng),
        driving_licence=ids.driving_licence(rng, origin),
        vehicle=ids.vehicle_plate(rng, origin),
        vin=ids.vin(rng),
        relatives=make_relatives(rng, lex, split, person),
    )


def make_clinician(
    rng: random.Random, lex: Lexicon, split: str, origin: str, specialty: str | None = None
) -> Clinician:
    person = make_person(rng, lex, split, origin)
    person = Person(person.first, person.last, person.sex, origin)
    return Clinician(
        person,
        specialty or rng.choice(_SPECIALTIES),
        ids.clinician_license(rng, origin),
        make_phone(rng, origin),
        make_email(rng, person, clinician=True),
    )


def make_encounter(rng: random.Random, lex: Lexicon, split: str, origin: str) -> Encounter:
    hospitals = lex.hospitals[:43] if origin == "indian" else lex.hospitals[43:]
    hospital = rng.choice(hospitals)
    code = "".join(w[0] for w in hospital.replace("-", " ").split() if w[0].isupper())[:5] or "HOSP"
    admission = date(2015, 1, 1) + timedelta(days=rng.randint(0, 3830))
    los = rng.randint(1, 14)
    return Encounter(
        hospital=hospital,
        hospital_code=code,
        admission=admission,
        discharge=admission + timedelta(days=los),
        imaging=admission + timedelta(days=rng.randint(0, los)),
        procedure=admission + timedelta(days=rng.randint(0, los)),
        follow_up=admission + timedelta(days=los + rng.randint(7, 45)),
        event=admission - timedelta(days=rng.randint(1, 120)),
        attending=make_clinician(rng, lex, split, origin),
        consultant=make_clinician(rng, lex, split, origin),
        radiologist=make_clinician(rng, lex, split, origin, "Radiology"),
        device_serial=ids.device_serial(rng),
        udi=ids.udi(rng),
        ip=ids.ip_address(rng),
        url=ids.portal_url(rng, hospital, origin),
    )
