"""Core data types shared by the generator, the detectors, the ensemble and the API.

Spans are half-open character offsets ``[start, end)`` into the note text.
Keeping the text out of the span object means a span can be checked against
the note it came from without ever duplicating PHI into another structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Category(StrEnum):
    """PHI categories produced by the corpus generator and the detectors."""

    NAME = "NAME"
    ADDRESS = "ADDRESS"
    DATE = "DATE"
    AGE = "AGE"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    NATIONAL_ID = "NATIONAL_ID"
    MRN = "MRN"
    HEALTH_PLAN = "HEALTH_PLAN"
    ACCOUNT = "ACCOUNT"
    LICENSE = "LICENSE"
    VEHICLE = "VEHICLE"
    DEVICE = "DEVICE"
    URL = "URL"
    IP = "IP"
    OTHER_ID = "OTHER_ID"


# Categories the corpus generator labels. OTHER_ID is only emitted by the
# strict-mode catch-all rules, so it never appears in gold data.
GOLD_CATEGORIES: tuple[Category, ...] = tuple(c for c in Category if c is not Category.OTHER_ID)

# Mapping to the 18 HIPAA Safe Harbor identifiers (45 CFR 164.514(b)(2)).
HIPAA_IDENTIFIERS: dict[Category, tuple[int, ...]] = {
    Category.NAME: (1,),
    Category.ADDRESS: (2,),
    Category.DATE: (3,),
    Category.AGE: (3,),
    Category.PHONE: (4, 5),
    Category.EMAIL: (6,),
    Category.NATIONAL_ID: (7,),
    Category.MRN: (8,),
    Category.HEALTH_PLAN: (9,),
    Category.ACCOUNT: (10,),
    Category.LICENSE: (11,),
    Category.VEHICLE: (12,),
    Category.DEVICE: (13,),
    Category.URL: (14,),
    Category.IP: (15,),
    Category.OTHER_ID: (18,),
}

HIPAA_LABELS: dict[int, str] = {
    1: "Names",
    2: "Geographic subdivisions smaller than a state",
    3: "Dates (except year) and ages over 89",
    4: "Telephone numbers",
    5: "Fax numbers",
    6: "Email addresses",
    7: "Social security (national identity) numbers",
    8: "Medical record numbers",
    9: "Health plan beneficiary numbers",
    10: "Account numbers",
    11: "Certificate or license numbers",
    12: "Vehicle identifiers and serial numbers",
    13: "Device identifiers and serial numbers",
    14: "Web URLs",
    15: "IP addresses",
    16: "Biometric identifiers (not textual, out of scope)",
    17: "Full-face photographs (not textual, out of scope)",
    18: "Any other unique identifying number or code",
}


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """A labelled character span. ``confidence`` is 1.0 for gold spans."""

    start: int
    end: int
    category: Category
    confidence: float = 1.0
    source: str = "gold"

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span bounds {self.start}:{self.end}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence out of range: {self.confidence}")

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end

    def covers(self, other: Span) -> bool:
        return self.start <= other.start and other.end <= self.end

    def __len__(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "category": str(self.category),
            "confidence": round(self.confidence, 4),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> Span:
        return cls(
            start=int(raw["start"]),  # type: ignore[call-overload]
            end=int(raw["end"]),  # type: ignore[call-overload]
            category=Category(str(raw["category"])),
            confidence=float(raw.get("confidence", 1.0)),  # type: ignore[arg-type]
            source=str(raw.get("source", "gold")),
        )


@dataclass(slots=True)
class Note:
    """A clinical note with its gold PHI spans and generation metadata."""

    note_id: str
    patient_id: str
    note_type: str
    fmt: str
    text: str
    spans: list[Span] = field(default_factory=list)
    date_order: str | None = None  # gold metadata: the numeric date convention, "dmy" or "mdy"

    def to_dict(self) -> dict[str, object]:
        return {
            "note_id": self.note_id,
            "patient_id": self.patient_id,
            "note_type": self.note_type,
            "fmt": self.fmt,
            "text": self.text,
            "spans": [s.to_dict() for s in self.spans],
            "date_order": self.date_order,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> Note:
        return cls(
            note_id=str(raw["note_id"]),
            patient_id=str(raw["patient_id"]),
            note_type=str(raw["note_type"]),
            fmt=str(raw["fmt"]),
            text=str(raw["text"]),
            spans=[Span.from_dict(s) for s in raw.get("spans", [])],  # type: ignore[union-attr]
            date_order=None if raw.get("date_order") is None else str(raw["date_order"]),
        )


def sort_spans(spans: list[Span]) -> list[Span]:
    """Sort by position, then by descending confidence so ties resolve deterministically."""
    return sorted(spans, key=lambda s: (s.start, -s.end, -s.confidence, str(s.category), s.source))
