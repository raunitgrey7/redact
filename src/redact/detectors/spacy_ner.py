"""Optional spaCy detector. Loads ``en_core_web_sm`` if installed, otherwise reports itself unavailable.

General-purpose NER is weak on clinical identifiers, so only PERSON, GPE/LOC
and digit-bearing DATE entities are mapped, with modest fixed confidences
that the ensemble can combine with the other detectors.
"""

from __future__ import annotations

import re

from redact.schema import Category, Span

_LABEL_MAP: dict[str, tuple[Category, float]] = {
    "PERSON": (Category.NAME, 0.6),
    "GPE": (Category.ADDRESS, 0.5),
    "LOC": (Category.ADDRESS, 0.45),
    "FAC": (Category.ADDRESS, 0.4),
    "DATE": (Category.DATE, 0.55),
}
_DATE_SHAPE_RE = re.compile(
    r"\d{1,4}[/.-]\d{1,2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*\d|\d\s*(?:st|nd|rd|th)?\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)",
    re.I,
)
_DURATION_RE = re.compile(
    r"\b(?:day|days|week|weeks|month|months|year|years|hour|hours|ago|past|last|next|daily|old)\b", re.I
)


def available() -> bool:
    try:
        import spacy  # noqa: F401

        return spacy.util.is_package("en_core_web_sm")
    except Exception:  # noqa: BLE001
        return False


class SpacyDetector:
    """Wraps the small English pipeline; NER only, parser and lemmatizer disabled for speed."""

    name = "spacy"

    def __init__(self) -> None:
        import spacy

        self.nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "attribute_ruler", "tagger"])
        self.nlp.max_length = 2_000_000

    def detect(self, text: str) -> list[Span]:
        out: list[Span] = []
        for ent in self.nlp(text).ents:
            mapping = _LABEL_MAP.get(ent.label_)
            if mapping is None:
                continue
            category, conf = mapping
            value = ent.text
            if category is Category.DATE and (
                not _DATE_SHAPE_RE.search(value)
                or _DURATION_RE.search(value)
                or re.fullmatch(r"\s*\d{4}\s*", value)
            ):
                continue
            start, end = ent.start_char, ent.end_char
            while end > start and text[end - 1] in " \n.,;:":
                end -= 1
            while start < end and text[start] in " \n":
                start += 1
            if end > start:
                out.append(Span(start, end, category, conf, "spacy"))
        return out
