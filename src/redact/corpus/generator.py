"""Note assembly: one patient and encounter in, several formatted notes out.

Each note type has a section recipe; each section draws from the template
pools. The same patient and encounter feed every note of that patient, so
dates and identifiers are consistent across the admission note, discharge
summary, radiology report, progress note and clinic letter, which is what the
per-patient date-shift consistency check relies on.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

from redact.corpus import templates as T
from redact.corpus.builder import NoteBuilder, Provider, Value
from redact.corpus.noise import NoiseConfig
from redact.corpus.people import Encounter, Patient, make_encounter, make_patient
from redact.dates import INDIAN_STYLES, PARTIAL_STYLES, WESTERN_STYLES, render_date
from redact.lexicon import Lexicon, get_lexicon
from redact.schema import Category, Note

NOTE_TYPES: tuple[str, ...] = ("admission", "discharge", "radiology", "progress", "letter")
FORMATS: tuple[str, ...] = ("prose", "keyvalue", "upper", "ocr")
GENERATOR_VERSION = "1.2"
_DMY_STYLES = frozenset({"dmy_slash", "dmy_dot", "dmy_dash", "dmy_slash_short"})
_MDY_STYLES = frozenset({"mdy_slash", "mdy_slash_short"})
DEFAULT_SEED = 42
DEFAULT_PATIENTS = 800


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    """Knobs that define a corpus; all of them are recorded in the manifest."""

    seed: int = DEFAULT_SEED
    n_patients: int = DEFAULT_PATIENTS
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    format_weights: tuple[float, ...] = (0.35, 0.30, 0.10, 0.25)
    extra_note_probability: tuple[float, ...] = (0.75, 0.55, 0.45, 0.35)


class Values:
    """Builds the placeholder provider map for one patient, encounter and note."""

    def __init__(self, rng: random.Random, lex: Lexicon, patient: Patient, enc: Encounter) -> None:
        self.rng, self.lex, self.p, self.e = rng, lex, patient, enc
        styles = INDIAN_STYLES if patient.origin == "indian" else WESTERN_STYLES
        # One numeric convention per note: Indian notes are day-first; Western notes are month-first
        # except one in five written day-first, as international hospitals do.
        self.date_order = "dmy" if patient.origin == "indian" or rng.random() < 0.2 else "mdy"
        banned = _MDY_STYLES if self.date_order == "dmy" else _DMY_STYLES
        usable = [s for s in styles if s not in banned]
        self.house_style = rng.choice([s for s in usable if s not in PARTIAL_STYLES])
        self.alt_style = rng.choice(
            [s for s in usable if s != self.house_style and s not in {"d_mon", "month_d"}]
        )
        self.pad = rng.random() < 0.7

    def date(self, d: object) -> Callable[[], Value]:
        def provide() -> Value:
            style = self.house_style if self.rng.random() < 0.8 else self.alt_style
            return render_date(d, style, self.pad), Category.DATE  # type: ignore[arg-type]

        return provide

    def partial(self, d: object) -> Callable[[], Value]:
        return lambda: (
            render_date(d, self.rng.choice(("d_mon", "month_d", "month_y")), False),
            Category.DATE,
        )  # type: ignore[arg-type]

    def pick(self, pool: tuple[str, ...]) -> Callable[[], Value]:
        return lambda: (self.rng.choice(pool), None)

    def national_id(self) -> Value:
        v = self.p.national_id
        if self.p.origin == "indian":
            v = self.rng.choice((f"{v[:4]} {v[4:8]} {v[8:]}", f"{v[:4]}-{v[4:8]}-{v[8:]}", v))
        elif self.rng.random() < 0.2:
            v = v.replace("-", " ")
        return v, Category.NATIONAL_ID

    def name_variant(self) -> Value:
        person = self.p.person
        return self.rng.choice((person.full, person.short, person.short, person.formal)), Category.NAME

    def relative(self) -> tuple[str, str, int]:
        rel, person, age = self.rng.choice(self.p.relatives)
        return rel, person.short, age

    def number(self, lo: float, hi: float, digits: int = 0) -> Callable[[], Value]:
        def provide() -> Value:
            v = self.rng.uniform(lo, hi)
            return (f"{v:.{digits}f}" if digits else str(int(v))), None

        return provide

    def build(self) -> dict[str, Provider]:
        values = self._patient_values()
        values.update(self._encounter_values())
        values.update(self._clinician_values())
        values.update(self._distractors())
        return values

    def _patient_values(self) -> dict[str, Provider]:
        p, rng = self.p, self.rng
        he, his, him = p.person.pronouns
        rel, rel_name, rel_age = self.relative()
        age_cat = Category.AGE if p.age > 89 else None
        return {
            "pt_name": self.name_variant,
            "pt_formal": (p.person.formal, Category.NAME),
            "pt_short": (p.person.short, Category.NAME),
            "pt_first": (p.person.first, Category.NAME),
            "pt_last": (p.person.last, Category.NAME),
            "pt_initials": (p.person.initials, Category.NAME),
            "dob": self.date(p.dob),
            "age": (str(p.age), age_cat),
            "sex": (p.person.sex, None),
            "sex_word": ("male" if p.person.sex == "M" else "female", None),
            "Mr": (p.person.honorific, None),
            "he": (he, None),
            "He": (he.capitalize(), None),
            "his": (his, None),
            "His": (his.capitalize(), None),
            "him": (him, None),
            "phone": lambda: (p.phone.render(rng), Category.PHONE),
            "alt_phone": lambda: (p.alt_phone.render(rng), Category.PHONE),
            "hosp_phone": lambda: (p.alt_phone.render(rng), Category.PHONE),
            "email": (p.email, Category.EMAIL),
            "address": lambda: (p.address.one_line(rng), Category.ADDRESS),
            "address2": lambda: (p.address.two_lines(rng), Category.ADDRESS),
            "city": (p.address.city.name, Category.ADDRESS),
            "national_id": self.national_id,
            "mrn": (p.mrn, Category.MRN),
            "health_plan": (p.health_plan, Category.HEALTH_PLAN),
            "account": (p.account, Category.ACCOUNT),
            "dl_no": (p.driving_licence, Category.LICENSE),
            "vehicle": (p.vehicle, Category.VEHICLE),
            "vin": (p.vin, Category.VEHICLE),
            "rel_rel": (rel, None),
            "rel_name": (rel_name, Category.NAME),
            "rel_first": (rel_name.split()[0], Category.NAME),
            "rel_age": (str(rel_age), None),
            "rel_age2": (str(rng.randint(40, 89)), None),
        }

    def _encounter_values(self) -> dict[str, Provider]:
        e, rng, p = self.e, self.rng, self.p
        return {
            "adm_date": self.date(e.admission),
            "dis_date": self.date(e.discharge),
            "img_date": self.date(e.imaging),
            "proc_date": self.date(e.procedure),
            "fu_date": self.date(e.follow_up),
            "event_date": self.date(e.event),
            "fu_partial": self.partial(e.follow_up),
            "year": lambda: (str(rng.randint(1995, e.admission.year - 1)), None),
            "los_day": (str((e.procedure - e.admission).days + 1), None),
            "img_time": lambda: (f"{rng.randint(0, 23):02d}:{rng.choice(('00', '15', '30', '45'))}", None),
            "hospital": (e.hospital, None),
            "hospital_city": (rng.choice(self.lex.cities[p.origin]).name, Category.ADDRESS),
            "other_hospital": (rng.choice(self.lex.hospitals), None),
            "ward": self.pick(T.WARDS),
            "bed": (str(rng.randint(1, 40)), None),
            "device_sn": (e.device_serial, Category.DEVICE),
            "udi": (e.udi, Category.DEVICE),
            "ip": (e.ip, Category.IP),
            "url": (e.url, Category.URL),
        }

    def _clinician_values(self) -> dict[str, Provider]:
        e, rng = self.e, self.rng
        return {
            "dr_name": (e.attending.person.short, Category.NAME),
            "dr_last": (e.attending.person.last, Category.NAME),
            "dr_specialty": (e.attending.specialty, None),
            "dr_reg": (e.attending.licence, Category.LICENSE),
            "dr_phone": lambda: (e.attending.phone.render(rng), Category.PHONE),
            "dr_email": (e.attending.email, Category.EMAIL),
            "cons_name": (e.consultant.person.short, Category.NAME),
            "cons_last": (e.consultant.person.last, Category.NAME),
            "cons_specialty": (e.consultant.specialty, None),
            "cons_phone": lambda: (e.consultant.phone.render(rng), Category.PHONE),
            "rad_name": (e.radiologist.person.short, Category.NAME),
            "rad_reg": (e.radiologist.licence, Category.LICENSE),
            "rad_email": (e.radiologist.email, Category.EMAIL),
        }

    def _distractors(self) -> dict[str, Provider]:
        return {
            "complaint": self.pick(T.COMPLAINTS),
            "duration": self.pick(T.DURATIONS),
            "dx": self.pick(T.DIAGNOSES),
            "dx2": self.pick(T.DIAGNOSES),
            "procedure": self.pick(T.PROCEDURES),
            "complication": self.pick(T.COMPLICATIONS),
            "device_kind": self.pick(T.DEVICE_KINDS),
            "device_make": self.pick(T.DEVICE_MAKES),
            "allergy": self.pick(T.ALLERGIES),
            "smoking": self.pick(T.SMOKING),
            "alcohol": self.pick(T.ALCOHOL),
            "occupation": self.pick(T.OCCUPATIONS),
            "language": self.pick(T.LANGUAGES),
            "lung_finding": self.pick(T.LUNG_FINDINGS),
            "abd_finding": self.pick(T.ABD_FINDINGS),
            "ecg_finding": self.pick(T.ECG_FINDINGS),
            "cxr_finding": self.pick(T.CXR_FINDINGS),
            "rad_finding": self.pick(T.RAD_FINDINGS),
            "incidental": self.pick(T.INCIDENTALS),
            "change": self.pick(T.CHANGES),
            "modality": self.pick(T.MODALITIES),
            "region": self.pick(T.REGIONS),
            "contrast": self.pick(T.CONTRASTS),
            "symptom_status": self.pick(T.SYMPTOM_STATUS),
            "eponym_sentence": self.pick(T.EPONYM_SENTENCES),
            "icd": self.pick(T.ICD_CODES),
            "cpt": self.pick(T.CPT_CODES),
            "drug": lambda: (self.rng.choice(self.lex.drugs), None),
            "drug2": lambda: (self.rng.choice(self.lex.drugs), None),
            "drug3": lambda: (self.rng.choice(self.lex.drugs), None),
            "dose": self.pick(T.DOSES),
            "dose2": self.pick(T.DOSES),
            "bp": lambda: (f"{self.rng.randint(90, 180)}/{self.rng.randint(55, 100)}", None),
            "hr": self.number(52, 128),
            "rr": self.number(12, 30),
            "spo2": self.number(86, 100),
            "temp": self.number(97.0, 103.5, 1),
            "weight": self.number(42, 110),
            "height": self.number(148, 190),
            "hb": self.number(7.5, 16.5, 1),
            "tlc": lambda: (str(self.rng.randint(3800, 19000)), None),
            "plt": self.number(0.9, 4.5, 2),
            "creat": self.number(0.5, 4.8, 1),
            "na": self.number(126, 148),
            "k": self.number(2.9, 6.1, 1),
            "glucose": self.number(68, 410),
            "hba1c": self.number(5.2, 12.8, 1),
            "urea": self.number(18, 140),
            "trop": self.number(0.01, 2.5, 2),
            "b12": self.number(150, 900),
        }


def _pick_lines(rng: random.Random, pool: list[str], k: int) -> list[str]:
    return rng.sample(pool, min(k, len(pool)))


def _header_lines(rng: random.Random, note_type: str, origin: str) -> list[str]:
    """Key-value header lines; which identifiers appear varies by note type."""
    keys = ["common", "id", "dob", "age"]
    if note_type in {"admission", "discharge"}:
        keys += ["address", "contact", "national_id", "insurance", "dates", "doctor", "hospital"]
    elif note_type == "radiology":
        keys += ["doctor", "hospital"]
    elif note_type == "letter":
        keys += ["address", "contact"]
    lines = []
    for key in keys:
        if key in {"national_id", "insurance", "hospital"} and rng.random() < 0.35:
            continue
        pool = T.HEADER_KV[key]
        if key == "national_id":
            pool = pool[:2] + pool[4:] if origin == "indian" else pool[2:4]
        lines.append(rng.choice(pool))
    return lines


def _sections(rng: random.Random, note_type: str) -> list[str]:
    """Return the body templates for a note type, in document order."""
    if note_type == "admission":
        return (
            _pick_lines(rng, T.CHIEF_COMPLAINT, 1)
            + _pick_lines(rng, T.HPI, rng.randint(3, 5))
            + _pick_lines(rng, T.PAST_HISTORY, rng.randint(1, 2))
            + _pick_lines(rng, T.SOCIAL_HISTORY, rng.randint(1, 3))
            + _pick_lines(rng, T.FAMILY_HISTORY, 1)
            + _pick_lines(rng, T.EXAMINATION, rng.randint(1, 3))
            + _pick_lines(rng, T.INVESTIGATIONS, rng.randint(1, 3))
            + _pick_lines(rng, T.ASSESSMENT_PLAN, rng.randint(2, 4))
            + _pick_lines(rng, T.SIGNATURE, 1)
        )
    if note_type == "discharge":
        return (
            ["DIAGNOSIS: {dx}; {dx2}."]
            + _pick_lines(rng, T.HOSPITAL_COURSE, rng.randint(3, 6))
            + _pick_lines(rng, T.DISCHARGE_MEDS, 1)
            + _pick_lines(rng, T.FOLLOW_UP, rng.randint(1, 3))
            + (_pick_lines(rng, T.BILLING, 1) if rng.random() < 0.6 else [])
            + _pick_lines(rng, T.SIGNATURE, 1)
        )
    if note_type == "radiology":
        return (
            ["EXAM: {modality} {region}   Date of Exam: {img_date}"]
            + _pick_lines(rng, T.RADIOLOGY_INDICATION, 1)
            + _pick_lines(rng, T.RADIOLOGY_TECHNIQUE, 1)
            + _pick_lines(rng, T.RADIOLOGY_FINDINGS, rng.randint(2, 3))
            + _pick_lines(rng, T.RADIOLOGY_IMPRESSION, 1)
            + _pick_lines(rng, T.RADIOLOGY_SIGNATURE, 1)
        )
    if note_type == "progress":
        return [T.PROGRESS[0]] + _pick_lines(rng, T.PROGRESS[1:], rng.randint(3, 5))
    return (
        _pick_lines(rng, T.LETTER, 1)
        + _pick_lines(rng, T.LETTER_BODY, rng.randint(3, 5))
        + _pick_lines(rng, T.LETTER_CLOSE, 1)
    )


def assemble(
    rng: random.Random, values: dict[str, Provider], note_type: str, fmt: str, origin: str, noise: NoiseConfig
) -> tuple[str, list]:
    """Fill the recipe for ``note_type`` in layout ``fmt`` and return text plus spans."""
    builder = NoteBuilder(rng, noise=noise if fmt == "ocr" else None, upper=fmt == "upper")
    layout = rng.choice(("prose", "keyvalue")) if fmt in {"ocr", "upper"} else fmt
    title = {
        "admission": "ADMISSION NOTE",
        "discharge": "DISCHARGE SUMMARY",
        "radiology": "RADIOLOGY REPORT",
        "progress": "PROGRESS NOTE",
        "letter": "CLINIC LETTER",
    }[note_type]
    if note_type != "letter":
        builder.fill(f"{title}\n{{hospital}}\n\n", values)
        if layout == "keyvalue" and rng.random() < 0.3 and note_type != "progress":
            builder.fill(rng.choice(T.TABLE_HEADER) + "\n\n", values)
        elif layout == "keyvalue" or note_type != "progress":
            for line in _header_lines(rng, note_type, origin):
                builder.fill(line + "\n", values)
            builder.add("\n")
    else:
        builder.fill("{hospital}\n{hospital_city}\n{fu_date}\n\n", values)
    separator = "\n\n" if layout == "prose" else "\n"
    for template in _sections(rng, note_type):
        builder.fill(template + separator, values)
    return builder.build()


def generate_patient_notes(
    rng: random.Random, lex: Lexicon, cfg: GeneratorConfig, split: str, index: int
) -> list[Note]:
    """All notes for one synthetic patient; the admission note is always present."""
    origin = "indian" if rng.random() < 0.6 else "western"
    enc = make_encounter(rng, lex, split, origin)
    patient = make_patient(rng, lex, split, index, enc.admission, enc.hospital_code, origin)
    types = ["admission"] + [
        t for t, p in zip(NOTE_TYPES[1:], cfg.extra_note_probability, strict=True) if rng.random() < p
    ]
    notes: list[Note] = []
    for note_type in types:
        fmt = rng.choices(FORMATS, weights=cfg.format_weights, k=1)[0]
        provider = Values(rng, lex, patient, enc)
        text, spans = assemble(rng, provider.build(), note_type, fmt, origin, cfg.noise)
        notes.append(
            Note(f"{patient.pid}-{note_type}", patient.pid, note_type, fmt, text, spans, provider.date_order)
        )
    return notes


def generate_corpus(
    cfg: GeneratorConfig, split_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> dict[str, list[Note]]:
    """Generate the full corpus split by patient into train, dev and test."""
    lex = get_lexicon()
    rng = random.Random(cfg.seed)
    n_train = int(cfg.n_patients * split_fractions[0])
    n_dev = int(cfg.n_patients * split_fractions[1])
    out: dict[str, list[Note]] = {"train": [], "dev": [], "test": []}
    for index in range(cfg.n_patients):
        split = "train" if index < n_train else "dev" if index < n_train + n_dev else "test"
        out[split].extend(generate_patient_notes(rng, lex, cfg, split, index))
    return out
