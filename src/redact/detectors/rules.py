"""Rule-based PHI detector: regular expressions, check digits and dictionaries.

Rules are the deterministic backbone. They need no training, every hit names
the rule that produced it (the ``source`` field), and a checksum-validated
identifier is evidence a sequence model cannot provide. Digit patterns run on
the confusable-normalised copy of the text so OCR damage such as "2O24" still
matches; offsets are identical in both strings because the normalisation is
length preserving.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from redact import checksums
from redact.lexicon import MONTHS, Lexicon, get_lexicon
from redact.schema import Category, Span
from redact.text import Token, normalise_confusables, tokenize


def _month_alternation() -> str:
    forms: set[str] = {"Sept", "SEPT"}
    for m in MONTHS:
        forms.update({m, m.upper(), m[:3], m[:3].upper()})
    return "(?:" + "|".join(sorted(forms, key=len, reverse=True)) + ")"


MONTH = _month_alternation()
_ORD = r"(?:st|nd|rd|th|ST|ND|RD|TH)?"

_DATE_PATTERNS: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"(?<![\d/.-])(\d{4})-(\d{2})-(\d{2})(?!\d)(?![/.-]\d)"), "iso", 0.95),
    (re.compile(r"(?<![\d/.-])(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?!\d)(?![/.-]\d)"), "numeric", 0.9),
    (re.compile(rf"(?<!\w)(\d{{1,2}}){_ORD}[ \n]+{MONTH}\.?,?[ \n]+(\d{{4}})(?!\d)"), "dmy_words", 0.95),
    (re.compile(rf"(?<!\w){MONTH}\.?[ \n]+(\d{{1,2}}){_ORD},?[ \n]+(\d{{4}})(?!\d)"), "mdy_words", 0.95),
    (re.compile(rf"(?<!\w)(\d{{1,2}})-{MONTH}-(\d{{4}})(?!\d)"), "dmy_dash_words", 0.95),
    (re.compile(rf"(?<!\w)(\d{{1,2}}){_ORD}[ \n]+{MONTH}(?!\w)(?![ \n]*,?[ \n]*\d{{4}})"), "partial_dm", 0.8),
    (re.compile(rf"(?<!\w){MONTH}[ \n]+(\d{{1,2}})(?!\d)(?![ \n]*,?[ \n]*\d{{4}})"), "partial_md", 0.75),
    (re.compile(rf"(?<!\w){MONTH}[ \n]+(\d{{4}})(?!\d)"), "month_year", 0.7),
)

_AGE_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (
        re.compile(
            r"(?<!\d)(\d{2,3})(?:\s*-\s*|\s+)(?:year|years|yr|yrs|y)(?:\s*-\s*|\s+)?(?:old|of age)(?!\w)",
            re.I,
        ),
        0.95,
    ),
    (re.compile(r"(?<!\w)(?:aged|age)\s*[:=]?\s*(\d{2,3})(?!\d)", re.I), 0.9),
    (re.compile(r"(?<!\d)(\d{2,3})\s*(?:yo|y/o|y\.o\.)(?!\w)", re.I), 0.9),
    (re.compile(r"(?<!\d)(\d{2,3})\s*(?:years|yrs)(?!\w)(?!\s*(?:ago|back|later|since|of))", re.I), 0.8),
    (re.compile(r"(?<!\w)Age(?:\s*/\s*Sex)?\s*[:.]?\s*(\d{2,3})(?!\d)", re.I), 0.9),
    (re.compile(r"\(\s*(\d{2,3})\s*/?\s*[MF]\s*\)"), 0.85),
    (re.compile(r"(?<![\d/.])(\d{2,3})\s*/\s*[MF](?!\w)"), 0.85),
)

_PHONE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![\w+])(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\w)"),
    re.compile(r"(?<![\w+])(?:\+91[\s-]?|0)\d{2,4}[\s-]\d{4}[\s-]?\d{4}(?!\w)"),
    re.compile(r"(?<![\w+])(?:\+1[\s-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)"),
)
_PHONE_LABEL = re.compile(
    r"(?:phone|ph|tel|telephone|mobile|mob|contact|fax|cell|call|helpline|appointments|reached on|contacted on|alt|at)\s*[:.\-]?\s*$",
    re.I,
)

_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,120}\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.I)
_IP_RE = re.compile(
    r"(?<![\w.])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?![\w.])"
)
_IP_LABEL = re.compile(r"\bIP(?:\s+address)?\s*[:#]?\s*$", re.I)

# Unlabelled identifier formats; the validator (if any) decides the confidence.
Validator = Callable[[str], bool] | None
_FORMAT_RULES: tuple[tuple[re.Pattern[str], Category, float, float | None, Validator, str], ...] = (
    (
        re.compile(r"(?<![\w-])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![\w-])"),
        Category.NATIONAL_ID,
        0.9,
        0.35,
        checksums.verhoeff_valid,
        "aadhaar",
    ),
    (
        re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}(?![\w-])"),
        Category.NATIONAL_ID,
        0.85,
        None,
        None,
        "ssn",
    ),
    (re.compile(r"(?<!\w)MR\d{9}(?!\w)"), Category.MRN, 0.95, 0.6, checksums.luhn_valid, "mrn_luhn"),
    (re.compile(r"(?<!\w)[A-Z]{2,6}/\d{4}/\d{6}(?!\w)"), Category.MRN, 0.8, None, None, "mrn_slash"),
    (re.compile(r"(?<!\w)[A-Z]{2,6}/\d{4}/\d{8}(?!\w)"), Category.HEALTH_PLAN, 0.8, None, None, "policy"),
    (re.compile(r"(?<!\w)PMJAY-[A-Z]{2}-\d{10}(?!\w)"), Category.HEALTH_PLAN, 0.95, None, None, "pmjay"),
    (
        re.compile(
            r"(?<!\w)\d[AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]\d-[AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]\d-[AC-HJKMNP-RT-Y]{2}\d{2}(?!\w)"
        ),
        Category.HEALTH_PLAN,
        0.9,
        None,
        None,
        "mbi",
    ),
    (re.compile(r"(?<!\w)[A-Z]{3}-\d{3}-\d{3}-\d{3}(?!\w)"), Category.HEALTH_PLAN, 0.8, None, None, "bcbs"),
    (re.compile(r"(?<!\w)[A-Z]{3}\d{9}(?!\w)"), Category.HEALTH_PLAN, 0.6, None, None, "member"),
    (re.compile(r"(?<!\w)[A-Z]{3}-\d{7}(?!\w)"), Category.HEALTH_PLAN, 0.6, None, None, "tpa"),
    (re.compile(r"(?<!\w)IP/\d{4}/\d{6}(?!\w)"), Category.ACCOUNT, 0.8, None, None, "bill"),
    (re.compile(r"(?<!\w)00\d{8}(?!\w)"), Category.ACCOUNT, 0.6, None, None, "account"),
    (re.compile(r"(?<!\w)[A-Z]{2,5}/R/\d{5}(?!\w)"), Category.LICENSE, 0.9, None, None, "council"),
    (re.compile(r"(?<!\w)[A-Z]{2,5}-\d{5}(?!\w)"), Category.LICENSE, 0.6, None, None, "council_dash"),
    (re.compile(r"(?<!\w)[A-Z]{2}-\d{13}(?!\w)"), Category.LICENSE, 0.85, None, None, "dl_in"),
    (re.compile(r"(?<!\w)[12]\d{9}(?!\w)"), Category.LICENSE, 0.5, None, checksums.npi_valid, "npi"),
    (
        re.compile(r"(?<!\w)[ABFGMPRX][A-Z]\d{7}(?!\w)"),
        Category.LICENSE,
        0.85,
        None,
        checksums.dea_valid,
        "dea",
    ),
    (
        re.compile(r"(?<!\w)(?=[A-HJ-NPR-Z0-9]*\d)(?=[A-HJ-NPR-Z0-9]*[A-Z])[A-HJ-NPR-Z0-9]{17}(?!\w)"),
        Category.VEHICLE,
        0.95,
        None,
        checksums.vin_valid,
        "vin",
    ),
    (
        re.compile(r"(?<!\w)[A-Z]{2}[ -]?\d{2}[ -]?[A-Z]{1,2}[ -]?\d{4}(?!\w)"),
        Category.VEHICLE,
        0.7,
        None,
        None,
        "plate_in",
    ),
    (
        re.compile(r"\([0O][1lI]\)\d{14}\([2Z][1lI]\)[A-Z0-9]{4,}"),
        Category.DEVICE,
        0.97,
        0.8,
        lambda v: checksums.gs1_valid(v[4:18]),
        "udi",
    ),
    (re.compile(r"(?<!\w)[A-Z]{3}\d{6}[A-Z](?!\w)"), Category.DEVICE, 0.7, None, None, "serial_alpha"),
    (
        re.compile(r"(?<!\w)(?:PM|ICD|PMP|CGM|VAD)-\d{4}-\d{4}(?!\w)"),
        Category.DEVICE,
        0.85,
        None,
        None,
        "serial_dash",
    ),
    (re.compile(r"(?<!\w)SN\d{9}(?!\w)"), Category.DEVICE, 0.85, None, None, "serial_sn"),
)

# Labelled identifier values: label keyword, optional separator, value shape.
_LABELS: dict[Category, tuple[str, str]] = {
    Category.MRN: (
        r"MRN|UHID|Hosp(?:ital)?\.?\s*No\.?|Medical\s+Record\s+(?:No|Number)\.?|Patient\s+ID|CR\s*No\.?|IP\s*No\.?",
        r"MR\d{9}|[A-Z]{2,6}/\d{4}/\d{6}|\d{8,10}",
    ),
    Category.NATIONAL_ID: (
        r"Aadhaar|Aadhar|SSN|Social\s+Security\s+(?:No|Number)\.?|ID\s+Proof\s*\(Aadhaar\)",
        r"\d{4}[ -]?\d{4}[ -]?\d{4}|\d{3}[ -]\d{2}[ -]\d{4}",
    ),
    Category.HEALTH_PLAN: (
        r"Policy(?:\s*No\.?)?|Member\s+ID|Insurance(?:\s+ID|\s+details)?|Health\s+Plan(?:\s+ID)?|TPA(?:\s*/\s*Insurer)?\s*ID|insurer\s+reference|under\s+policy|approval\s+via|PMJAY\s+ID|Subscriber\s+ID",
        r"[A-Z]{2,6}/\d{4}/\d{8}|PMJAY-[A-Z]{2}-\d{10}|[A-Z]{3}-\d{7}|[A-Z]{3}\d{9}|[A-Z]{3}-\d{3}-\d{3}-\d{3}|\d[A-Z][A-Z0-9]\d-[A-Z][A-Z0-9]\d-[A-Z]{2}\d{2}",
    ),
    Category.ACCOUNT: (
        r"Account(?:\s*No\.?)?|A/c\s*No\.?|Bill(?:ing)?\s*(?:No\.?|Account|ID)|bill\s+no\.?|under\s+account",
        r"00\d{8}|IP/\d{4}/\d{6}",
    ),
    Category.LICENSE: (
        r"Reg\.?\s*No\.?|Registration\s+No\.?|NPI(?:/Reg)?|DEA|Licen[cs]e\s+(?:No\.?|number)|Driving\s+licen[cs]e(?:\s+number)?|DL\s*No\.?|\((?=[A-Z]{2,5}[/-])",
        r"[A-Z]{2,5}/R/\d{5}|[A-Z]{2,5}-\d{5}|\d{10}|[A-Z]{2}\d{7}|[A-Z]{2}-\d{13}|[A-Z]\d{8}",
    ),
    Category.VEHICLE: (
        r"VIN|registered|plate|vehicle",
        r"[A-HJ-NPR-Z0-9]{17}|[A-Z]{2}[ -]?\d{2}[ -]?[A-Z]{1,2}[ -]?\d{4}|[A-Z]{3}-\d{4}",
    ),
    Category.DEVICE: (
        r"S/N|SN|Serial(?:\s+(?:No\.?|number))?|UDI|Device\s+ID",
        r"\(01\)\d{14}\(21\)[A-Z0-9]{4,}|[A-Z]{3}\d{6}[A-Z]|(?:PM|ICD|PMP|CGM|VAD)-\d{4}-\d{4}|SN\d{9}",
    ),
}
_LABEL_VALUE_RES: dict[Category, re.Pattern[str]] = {
    cat: re.compile(rf"(?<!\w)(?:{labels})(?![A-Za-z])\s*[:#.\-|]*\s*(?P<value>{value})(?!\w)", re.I)
    for cat, (labels, value) in _LABELS.items()
}

_NAME_TOKEN = r"(?:[A-Z]'[A-Z][a-z]{1,30}|[A-Z][a-z]{1,30}(?:-[A-Z][a-z]{1,30})?|[A-Z]{2,30}|[A-Z]\.)"
_NAME_SEQ = rf"{_NAME_TOKEN}(?:,?[ \n]{_NAME_TOKEN}){{0,3}}"
_HONORIFIC_RE = re.compile(
    rf"(?<![A-Za-z])(?:Dr|DR|Mr|MR|Mrs|MRS|Ms|MS|Miss|MISS|Shri|SHRI|Smt|SMT|Prof|PROF|Kumari|KUMARI|Master|MASTER)\.?[ \n]+(?P<name>{_NAME_SEQ})"
)
_NAME_LABEL_RE = re.compile(
    r"(?<!\w)(?i:Patient\s+Name|Pt\.?\s+Name|Name\s+of\s+Patient|Name|Patient|Pt|Attending\s+Physician|Consultant|Treating\s+Doctor|Under\s+the\s+care\s+of|Referred\s+by|Reported\s+by|Signed(?:\s+by)?|Dictated\s+by|Electronically\s+signed(?:\s+by)?|Emergency\s+Contact|Next\s+of\s+kin|Informant|Guardian|Seen\s+(?:with|by)|Discussed\s+with|certify\s+that|Family|cc|Re|Dear|by|with)(?![A-Za-z])\s*[:\-|.]*\s*\(?"
    rf"(?:(?i:Dr|Mr|Mrs|Ms|Miss|Shri|Smt|Prof)\.?\s+)?(?P<name>{_NAME_SEQ})",
)
_RELATION_RE = re.compile(
    rf"(?<![A-Za-z])(?i:son|daughter|wife|husband|father|mother|brother|sister|nephew|niece|grandson|granddaughter|spouse|kin)(?![A-Za-z])\s*,?\s+(?P<name>{_NAME_SEQ})"
)
_SUBJECT_RE = re.compile(
    rf"(?<![A-Za-z'.-])(?P<name>{_NAME_SEQ})"
    r"(?:\s+(?:\(\d{2,3}\s*/?\s*[MFmf]\)\s+)?"
    r"(?i:is\s+an?\s+\d{2,3}|was\s+(?:admitted|brought|transferred|discharged|last\s+seen|reviewed|seen)"
    r"|presented|reports|lives\s+at|developed|underwent|attended|signed)(?![A-Za-z])"
    r"|,\s+(?i:aged)\s+\d{2,3})"
)
_HONORIFIC_TAIL_RE = re.compile(r"(?<![A-Za-z])(?i:dr|mr|mrs|ms|miss|shri|smt|prof|master|kumari)\.?\s+$")
_FORMAL_RE = re.compile(
    r"(?<![A-Za-z,] )(?<![A-Za-z])(?P<name>(?:[A-Z][a-z]+|[A-Z]{2,})(?:-[A-Z][a-z]+)?, (?:[A-Z][a-z]+|[A-Z]{2,}))(?=\s*(?:\(|(?i:is|was|aged)\b))"
)
_ORG_WORDS = frozenset(
    {
        "hospital",
        "hospitals",
        "medical",
        "clinic",
        "institute",
        "memorial",
        "university",
        "college",
        "centre",
        "center",
        "health",
        "healthcare",
        "medcity",
        "medicity",
        "sciences",
        "research",
        "trust",
        "foundation",
        "nagar",
        "road",
        "street",
        "marg",
        "vihar",
        "enclave",
        "colony",
        "apartments",
        "towers",
        "residency",
        "heights",
        "layout",
        "block",
        "sector",
        "lane",
        "avenue",
        "drive",
        "boulevard",
        "court",
        "place",
        "way",
    }
)
_DISEASE_WORDS = frozenset(
    {
        "disease",
        "syndrome",
        "sign",
        "signs",
        "catheter",
        "tube",
        "score",
        "scale",
        "test",
        "tests",
        "class",
        "triad",
        "solution",
        "lactate",
        "node",
        "phenomenon",
        "oesophagus",
        "esophagus",
        "lymphoma",
        "sarcoma",
        "tumour",
        "tumor",
        "palsy",
        "dementia",
        "respiration",
        "sounds",
        "encephalopathy",
        "manoeuvre",
        "maneuver",
        "fracture",
        "point",
        "law",
        "reflex",
        "effect",
        "procedure",
        "criteria",
        "classification",
        "stage",
        "grade",
        "negative",
        "positive",
        "and",
    }
)
NAME_STOP = frozenset(
    [
        "hosp",
        "cr",
        "no",
        "mrn",
        "uhid",
        "dob",
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "on",
        "in",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "was",
        "is",
        "were",
        "are",
        "be",
        "been",
        "has",
        "have",
        "had",
        "not",
        "no",
        "if",
        "as",
        "this",
        "that",
        "who",
        "whom",
        "which",
        "over",
        "under",
        "after",
        "before",
        "per",
        "via",
        "re",
        "dob",
        "mrn",
        "uhid",
        "age",
        "sex",
        "phone",
        "tel",
        "email",
        "address",
        "reg",
        "no",
        "npi",
        "dea",
        "hospital",
        "clinic",
        "medical",
        "centre",
        "center",
        "institute",
        "memorial",
        "university",
        "college",
        "ward",
        "bed",
        "unit",
        "department",
        "consultant",
        "radiologist",
        "physician",
        "doctor",
        "nurse",
        "surgeon",
        "specialist",
        "medicine",
        "surgery",
        "cardiology",
        "neurology",
        "nephrology",
        "radiology",
        "pulmonology",
        "orthopaedics",
        "geriatrics",
        "emergency",
        "endocrinology",
        "gastroenterology",
        "opd",
        "icu",
        "ccu",
        "hdu",
        "general",
        "internal",
        "dept",
        "daily",
        "review",
        "follow",
        "plan",
        "date",
        "dated",
        "dictated",
        "transcribed",
        "signed",
        "electronically",
        "contact",
        "ph",
        "fax",
        "mobile",
        "alt",
        "next",
        "kin",
        "son",
        "daughter",
        "wife",
        "husband",
        "father",
        "mother",
        "brother",
        "sister",
        "nephew",
        "niece",
        "grandson",
        "granddaughter",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "shri",
        "smt",
        "kumari",
        "master",
        "miss",
        "yours",
        "sincerely",
        "kind",
        "regards",
        "dear",
        "thank",
        "thanks",
        "cc",
        "please",
        "also",
        "however",
        "then",
        "when",
        "while",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "seen",
        "reviewed",
        "examined",
        "discussed",
        "informed",
        "advised",
        "started",
        "continued",
        "referred",
        "admitted",
        "transferred",
        "known",
        "case",
        "history",
        "patient",
        "pt",
        "male",
        "female",
        "years",
        "year",
        "old",
        "aged",
        "day",
        "days",
        "today",
        "tomorrow",
        "yesterday",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "consent",
        "code",
        "status",
        "full",
        "note",
        "summary",
        "report",
        "exam",
        "examination",
        "findings",
        "impression",
        "technique",
        "indication",
        "comparison",
        "assessment",
        "plan",
        "labs",
        "vitals",
        "medications",
        "allergies",
        "social",
        "family",
        "past",
        "presenting",
        "chief",
        "complaint",
        "course",
        "discharge",
        "admission",
        "progress",
        "clinic",
        "letter",
        "telemedicine",
        "video",
        "call",
        "tel",
        "reports",
        "denies",
        "confirms",
        "visits",
        "lives",
        "works",
        "resides",
        "drives",
        "involved",
        "towed",
        "verified",
        "preferred",
        "language",
        "occupation",
        "retired",
        "bedside",
        "slept",
        "well",
        "switch",
        "continue",
        "stop",
        "start",
        "monitor",
        "return",
        "report",
        "lab",
        "results",
        "login",
        "details",
        "portal",
        "account",
        "claim",
        "form",
        "sent",
        "policy",
        "insurance",
        "billing",
        "final",
        "bill",
        "insurer",
        "reference",
        "cashless",
        "approval",
        "tpa",
        "pre-authorisation",
        "submitted",
        "settled",
        "reg",
        "registration",
        "npi/reg",
        "number",
        "id",
        "proof",
        "aadhaar",
        "ssn",
        "s/n",
        "sn",
        "udi",
        "vin",
        "ip",
        "url",
        "department",
        "of",
        "consultant,",
        "condition",
        "stable",
        "afebrile",
        "tolerating",
        "oral",
        "diet",
        "improved",
        "steadily",
        "mobilising",
        "independently",
        "underwent",
        "without",
        "complication",
        "implanted",
        "serial",
        "pacemaker",
        "interrogation",
        "showed",
        "normal",
        "device",
        "function",
        "insulin",
        "pump",
        "settings",
        "educator",
        "repeat",
        "imaging",
        "developed",
        "managed",
        "updated",
        "telephone",
        "arranged",
        "joined",
        "critical",
        "finding",
        "communicated",
        "recommend",
        "osseous",
        "structures",
        "unremarkable",
        "incidental",
        "interval",
        "surgical",
        "clips",
        "consistent",
        "prior",
        "noted",
        "situ",
        "leads",
        "intact",
        "per",
        "implant",
        "card",
        "impression",
        "recommend",
        "discussed",
        "by",
        "critical",
        "at",
        "on",
        "electronically",
        "signed",
        "reported",
        "dictated",
        "transcribed",
        "consultant",
        "radiologist",
        "re",
        "to",
        "whom",
        "it",
        "concern",
        "certify",
        "under",
        "my",
        "care",
        "kind",
        "regards",
        "with",
        "regards",
        "yours",
        "sincerely",
        "cc",
        "attended",
        "consultation",
        "returned",
        "requested",
        "grateful",
        "again",
        "labs",
        "today",
        "cultures",
        "negative",
        "date",
        "switch",
        "reports",
        "slept",
        "at",
        "bedside",
        "device",
        "check",
        "functioning",
        "normally",
        "resolving",
        "bed",
        "pt",
        "mrn",
        "hb",
        "creatinine",
        "na",
        "k",
        "chest",
        "abdomen",
        "t",
        "hr",
        "bp",
        "spo2",
        "ra",
        "s",
        "o",
        "a",
        "p",
        "ap",
    ]
)
_ADDRESS_LABEL_RE = re.compile(
    r"(?<!\w)(?:Residential\s+Address|Permanent\s+Address|Address|Resides\s+at|Lives\s+at|Address\s+of)\s*[:\-]?[ \t]*\n?",
    re.I,
)
_ADDRESS_STOP_RE = re.compile(
    r"\s+(?:with|and|where|who|since|for|from|in|on|at)\s+|\.\s+(?=[A-Z])|\s+\|\s+|\t"
)
_PIN_RE = re.compile(r"(?<=[ \-])(?<![\d-] )[1-9]\d{5}(?![\d-])")
_US_STATES = "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
_ZIP_RE = re.compile(rf"(?<!\w)(?:{_US_STATES})\s+\d{{5}}(?:-\d{{4}})?(?!\d)")
_CHUNK_SPLIT_RE = re.compile(r",\s*")


def _name_tokens_ok(
    tokens: list[str], followers: list[str], upper_doc: bool, lex: Lexicon, first_is_name: bool = False
) -> list[str]:
    """Cut a candidate token sequence at the first stop word, organisation word, drug or clinical word.

    Single-letter initials ("A.") are never stop words. A surname that doubles as a common word
    ("Ward", "Grant") is kept when capitalised, not followed by a digit ("Ward 7"), and either not the
    first token or directly after an honorific.
    """
    kept: list[str] = []
    for i, tok in enumerate(tokens):
        low = tok.lower().rstrip(".")
        initial = len(low) == 1 and tok[0].isupper()
        ambiguous = (
            (i > 0 or first_is_name)
            and tok[0].isupper()
            and low in lex.ambiguous_surnames
            and not followers[i][:1].isdigit()
        )
        blocked = low in NAME_STOP or low in _ORG_WORDS or low in lex.drug_set or low in lex.clinical_set
        if blocked and not initial and not ambiguous:
            break
        kept.append(tok)
    if upper_doc and len(kept) > 2 and not all(t.lower() in lex.known_first | lex.known_last for t in kept):
        kept = kept[:2]
    return kept


def _locate(text: str, start: int, tokens: list[str]) -> list[tuple[int, int]]:
    """Offsets of ``tokens``, searched in order from ``start``."""
    out: list[tuple[int, int]] = []
    cursor = start
    for tok in tokens:
        pos = text.index(tok, cursor)
        out.append((pos, pos + len(tok)))
        cursor = pos + len(tok)
    return out


def _is_upper_doc(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.9


def _dedupe(spans: Iterable[Span]) -> list[Span]:
    best: dict[tuple[int, int, Category], Span] = {}
    for s in spans:
        key = (s.start, s.end, s.category)
        if key not in best or s.confidence > best[key].confidence:
            best[key] = s
    return sorted(best.values())


class RuleDetector:
    """Regex, checksum and dictionary rules with calibrated per-rule confidences."""

    name = "rules"

    def __init__(self, lexicon: Lexicon | None = None) -> None:
        self.lex = lexicon or get_lexicon()
        cities = sorted(self.lex.city_names, key=len, reverse=True)
        self._city_re = re.compile(
            r"(?<![A-Za-z])(?:" + "|".join(re.escape(c) for c in cities) + r")(?![A-Za-z])", re.I
        )

    # Public API.
    def detect(self, text: str) -> list[Span]:
        norm = normalise_confusables(text)
        spans: list[Span] = []
        spans += self._simple(text)
        spans += self._dates(norm)
        spans += self._ages(norm)
        spans += self._phones(norm)
        spans += self._labelled_ids(norm, text)
        spans += self._format_ids(norm, text)
        spans += self._names(text)
        spans += self._addresses(text, norm)
        return _dedupe(spans)

    # Emails, URLs and IPs.
    def _simple(self, text: str) -> list[Span]:
        out = [Span(m.start(), m.end(), Category.EMAIL, 0.97, "rule:email") for m in _EMAIL_RE.finditer(text)]
        for m in _URL_RE.finditer(text):
            end = m.end()
            while end > m.start() and text[end - 1] in ".,;:)]'\"":
                end -= 1
            out.append(Span(m.start(), end, Category.URL, 0.96, "rule:url"))
        for m in _IP_RE.finditer(text):
            labelled = _IP_LABEL.search(text[max(0, m.start() - 20) : m.start()]) is not None
            out.append(Span(m.start(), m.end(), Category.IP, 0.95 if labelled else 0.85, "rule:ip"))
        return out

    def _dates(self, norm: str) -> list[Span]:
        out: list[Span] = []
        for pattern, kind, conf in _DATE_PATTERNS:
            for m in pattern.finditer(norm):
                if kind == "numeric" and not _valid_numeric_date(m):
                    continue
                if kind == "iso" and not (1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31):
                    continue
                context = norm[max(0, m.start() - 30) : m.start()].lower()
                boost = (
                    0.03
                    if re.search(
                        r"(?:dob|birth|d\.o\.b|admission|admitted|discharge|doa|dod|dated|exam|transcribed|dictated|on|from|to)\W*$",
                        context,
                    )
                    else 0.0
                )
                out.append(
                    Span(m.start(), m.end(), Category.DATE, min(0.98, conf + boost), f"rule:date_{kind}")
                )
        return out

    def _ages(self, norm: str) -> list[Span]:
        out: list[Span] = []
        for pattern, conf in _AGE_PATTERNS:
            for m in pattern.finditer(norm):
                value = int(m.group(1))
                if 90 <= value <= 125:
                    out.append(Span(m.start(1), m.end(1), Category.AGE, conf, "rule:age"))
        return out

    def _phones(self, norm: str) -> list[Span]:
        out: list[Span] = []
        for pattern in _PHONE_PATTERNS:
            for m in pattern.finditer(norm):
                value = m.group()
                labelled = _PHONE_LABEL.search(norm[max(0, m.start() - 24) : m.start()]) is not None
                formatted = any(ch in value for ch in "+-() .")
                conf = 0.95 if labelled else 0.8 if formatted else 0.6
                out.append(Span(m.start(), m.end(), Category.PHONE, conf, "rule:phone"))
        return out

    def _labelled_ids(self, norm: str, text: str) -> list[Span]:
        out: list[Span] = []
        for cat, pattern in _LABEL_VALUE_RES.items():
            source_text = norm if cat in {Category.MRN, Category.NATIONAL_ID, Category.ACCOUNT} else text
            for m in pattern.finditer(source_text):
                out.append(Span(m.start("value"), m.end("value"), cat, 0.95, f"rule:label_{cat.lower()}"))
        return out

    def _format_ids(self, norm: str, text: str) -> list[Span]:
        out: list[Span] = []
        for pattern, cat, conf_ok, conf_fail, validator, name in _FORMAT_RULES:
            source_text = norm if name in {"aadhaar", "ssn", "account", "npi", "udi"} else text
            for m in pattern.finditer(source_text):
                conf: float | None = conf_ok
                if validator is not None and not validator(m.group()):
                    conf = conf_fail
                if conf is None:
                    continue
                out.append(Span(m.start(), m.end(), cat, conf, f"rule:{name}"))
        return out

    # Names: label context, honorifics and dictionaries.
    def _names(self, text: str) -> list[Span]:
        upper_doc = _is_upper_doc(text)
        out: list[Span] = []
        rules = (
            (_NAME_LABEL_RE, 0.93, "rule:name_label"),
            (_HONORIFIC_RE, 0.9, "rule:name_honorific"),
            (_RELATION_RE, 0.8, "rule:name_relation"),
            (_SUBJECT_RE, 0.85, "rule:name_subject"),
            (_FORMAL_RE, 0.85, "rule:name_formal"),
        )
        for pattern, conf, src in rules:
            for m in pattern.finditer(text):
                out.extend(self._name_span(text, m.start("name"), m.group("name"), conf, src, upper_doc))
        out.extend(self._dictionary_names(text, upper_doc))
        return out

    def _name_span(
        self, text: str, start: int, raw: str, conf: float, src: str, upper_doc: bool
    ) -> list[Span]:
        """Turn a regex name candidate into a span.

        The candidate is cut at stop words. A name wrapped onto the next line is followed when the
        continuation is a known name, or a capitalised non-stop word on a line that is not a
        "Label:" line. A span followed on the same line by an organisation word is dropped.
        """
        first_line, newline, rest = raw.partition("\n")
        tokens = [t for t in re.split(r"[ ,]+", first_line) if t]
        if newline:
            next_line = text[start + len(first_line) + 1 :].split("\n", 1)[0]
            label_line = ":" in next_line[:30]
            for tok in [t for t in re.split(r"[ ,]+", rest.split("\n", 1)[0]) if t]:
                low = tok.lower().rstrip(".")
                known = low in self.lex.known_first or low in self.lex.known_last
                if not (known or (tok[0].isupper() and low not in NAME_STOP and not label_line)):
                    break
                tokens.append(tok)
        positions = _locate(text, start, tokens)
        followers = [text[end : end + 8].lstrip(" \n,")[:1] for _, end in positions]
        honorific = _HONORIFIC_TAIL_RE.search(text[max(0, start - 10) : start]) is not None
        kept = _name_tokens_ok(tokens, followers, upper_doc, self.lex, first_is_name=honorific)
        if not kept or (len(kept) == 1 and len(kept[0]) < 2):
            return []
        end = positions[len(kept) - 1][1]
        if self._followed_by_org(text, end) or (len(kept) == 1 and kept[0].lower() in self.lex.eponym_set):
            return []
        return [Span(start, end, Category.NAME, conf, src)]

    def _followed_by_org(self, text: str, pos: int) -> bool:
        """True when the next two words on the same line name an organisation or a street."""
        tail = text[pos : pos + 40].split("\n", 1)[0].split()
        return any(w.strip(",.").lower() in _ORG_WORDS for w in tail[:2])

    def _dictionary_names(self, text: str, upper_doc: bool) -> list[Span]:
        tokens = tokenize(text)
        out: list[Span] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            low = tok.text.lower()
            if not _cap_like(tok) or low in NAME_STOP:
                i += 1
                continue
            if low in self.lex.known_first:
                seq = [tok]
                j = i + 1
                while (
                    j < len(tokens)
                    and len(seq) < 3
                    and _cap_like(tokens[j])
                    and tokens[j].text.lower() not in NAME_STOP | _ORG_WORDS
                    and tokens[j].start == tokens[j - 1].end + 1
                ):
                    seq.append(tokens[j])
                    j += 1
                if (
                    not self._followed_by_org(text, seq[-1].end)
                    and not self._is_eponym(text, seq)
                    and not any(t.text.lower() in self.lex.drug_set for t in seq)
                ):
                    conf = (
                        0.85
                        if len(seq) > 1 and any(t.text.lower() in self.lex.known_last for t in seq[1:])
                        else 0.7
                        if len(seq) > 1
                        else 0.5
                    )
                    out.append(Span(seq[0].start, seq[-1].end, Category.NAME, conf, "rule:name_dict"))
                i = j
                continue
            if (
                low in self.lex.known_last
                and not self._is_eponym(text, [tok])
                and not self._followed_by_org(text, tok.end)
            ):
                out.append(Span(tok.start, tok.end, Category.NAME, 0.4, "rule:name_dict"))
            i += 1
        return out

    def _is_eponym(self, text: str, seq: list[Token]) -> bool:
        if seq[0].text.lower() not in self.lex.eponym_set:
            return False
        tail = text[seq[-1].end : seq[-1].end + 24].lstrip("'s’ -\n").split()
        return (
            not tail
            or tail[0].strip(",.").lower() in _DISEASE_WORDS
            or text[seq[-1].end : seq[-1].end + 2] in {"'s", "’s"}
        )

    # Addresses: labelled blocks, then postal-code or city anchored chunk scans.
    def _addresses(self, text: str, norm: str) -> list[Span]:
        out: list[Span] = []
        for m in _ADDRESS_LABEL_RE.finditer(text):
            span = self._address_after_label(norm, m.end())
            if span is not None:
                out.append(span)
        out.extend(self._anchored_addresses(norm))
        return out

    def _address_after_label(self, text: str, start: int) -> Span | None:
        line_end = text.find("\n", start)
        line_end = len(text) if line_end == -1 else line_end
        value = text[start:line_end]
        cut = _ADDRESS_STOP_RE.search(value)
        if cut:
            value = value[: cut.start()]
        value = value.rstrip(" .;")
        if len(value.strip()) < 4 or not re.search(r"[A-Za-z]", value):
            return None
        end = start + len(value)
        if not re.search(r"\d{5,6}", value) and line_end < len(text):
            next_end = text.find("\n", line_end + 1)
            next_end = len(text) if next_end == -1 else next_end
            next_line = text[line_end + 1 : next_end]
            if re.match(r"^[A-Z][A-Za-z. ]+(?:\s*-\s*|,\s*|\s+)(?:[A-Z]{2}\s+)?\d{5,6}", next_line):
                end = line_end + 1 + len(next_line.rstrip(" .;"))
        return Span(
            start + (len(value) - len(value.lstrip())), end, Category.ADDRESS, 0.9, "rule:address_label"
        )

    def _anchored_addresses(self, text: str) -> list[Span]:
        out: list[Span] = []
        offset = 0
        for line in text.split("\n"):
            anchors = [(m.start(), m.end(), "postal") for m in _PIN_RE.finditer(line)]
            anchors += [(m.start(), m.end(), "postal") for m in _ZIP_RE.finditer(line)]
            anchors += [(m.start(), m.end(), "city") for m in self._city_re.finditer(line)]
            covered_until = -1
            for a_start, a_end, kind in sorted(anchors):
                if a_start < covered_until:
                    continue
                span = self._address_from_anchor(line, a_start, a_end, kind)
                if span is not None:
                    out.append(
                        Span(
                            span.start + offset,
                            span.end + offset,
                            span.category,
                            span.confidence,
                            span.source,
                        )
                    )
                    covered_until = span.end
            offset += len(line) + 1
        return out

    def _address_from_anchor(self, line: str, a_start: int, a_end: int, kind: str) -> Span | None:
        prefix = line[:a_start]
        chunks = _CHUNK_SPLIT_RE.split(prefix)
        last = chunks[-1].strip(" -")
        accepted: list[tuple[int, str]] = []
        pos = a_start
        if kind == "postal":
            if last and not self._is_city_chunk(last):
                return None
            if last:
                pos = prefix.rfind(last)
                accepted.append((pos, last))
            chunks = chunks[:-1]
        else:
            chunks = chunks[:-1] if not last else chunks[:-1] + [chunks[-1]]
            if last and not re.fullmatch(r"\s*", chunks[-1] if chunks else ""):
                chunks = chunks[:-1] if last == chunks[-1].strip(" -") else chunks
        for chunk in reversed(chunks):
            cleaned = _clean_chunk(chunk)
            if not cleaned or not self._is_address_chunk(cleaned):
                break
            pos = prefix.rfind(cleaned, 0, pos)
            if pos == -1:
                break
            accepted.append((pos, cleaned))
        has_street = any(self._street_like(c) for _, c in accepted)
        if has_street:
            return Span(accepted[-1][0], a_end, Category.ADDRESS, 0.85, "rule:address")
        if kind == "city":
            own_line = not prefix.strip() and not line[a_end:].strip(" .,")
            return Span(a_start, a_end, Category.ADDRESS, 0.8 if own_line else 0.7, "rule:city")
        return None

    def _street_like(self, chunk: str) -> bool:
        words = chunk.split()
        if not words:
            return False
        if words[0][0].isdigit() or words[0].lower() in _ADDRESS_START_WORDS:
            return True
        return any(w.strip(".,").lower() in self.lex.street_suffixes for w in words)

    def _is_city_chunk(self, chunk: str) -> bool:
        if re.search(r"[.;:!?]\s", chunk):
            return False
        words = chunk.replace("-", " ").split()
        return len(words) <= 4 and all(w[0].isupper() or w.isupper() for w in words) and bool(words)

    def _is_address_chunk(self, chunk: str) -> bool:
        words = chunk.split()
        if not words or len(words) > 7:
            return False
        lower = {w.strip(".").lower() for w in words}
        if lower & {"with", "and", "where", "who", "was", "is", "lives", "resides", "from"}:
            return False
        if lower & self.lex.street_suffixes or lower & self.lex.city_names or lower & self.lex.region_names:
            return True
        return bool(re.search(r"\d", chunk)) or all(w[0].isupper() or w[0].isdigit() for w in words)


def _cap_like(tok: Token) -> bool:
    w = tok.text
    return len(w) >= 2 and w[0].isupper() and (w[1:].islower() or w.isupper())


_ADDRESS_LEAD_INS = frozenset({"lives", "resides", "patient", "address", "at", "in", "on", "of", "near"})
_ADDRESS_START_WORDS = frozenset({"h.no.", "h.no", "flat", "plot", "house", "apt", "door", "no."})


def _clean_chunk(chunk: str) -> str:
    """Strip label words and lead-ins such as 'Address: ' or 'Lives at ' from a chunk.

    The address proper starts at the first token that begins with a digit, is a
    housing word (Flat, H.No.) or starts a run of capitalised tokens.
    """
    chunk = re.sub(r"^(?:[^:|]*:\s*)", "", chunk).strip(" -")
    words = chunk.split()
    for i, word in enumerate(words):
        rest = words[i:]
        if word[0].isdigit() or word.lower() in _ADDRESS_START_WORDS:
            return " ".join(rest)
        if all(w[0].isupper() or w[0].isdigit() for w in rest) and word.lower() not in _ADDRESS_LEAD_INS:
            return " ".join(rest)
    return ""


def _valid_numeric_date(m: re.Match[str]) -> bool:
    a, b = int(m.group(1)), int(m.group(3))
    if a == 0 or b == 0 or a > 31 or b > 31:
        return False
    return a <= 12 or b <= 12
