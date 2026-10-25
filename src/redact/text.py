"""Tokenisation and OCR-confusable normalisation with exact offsets.

Every detector works on character offsets, so the tokenizer never loses or
re-flows text. The confusable map is length preserving by construction: the
normalised string lines up 1:1 with the original, which lets the rule engine
match digit patterns through OCR damage and report offsets in the original.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Letter runs include combining marks (Devanagari and other Indic matras, U+0300 accents) and the
# zero-width joiners Indic scripts use, so a name in an Indian script stays one token.
TOKEN_RE = re.compile(r"(?:[^\W\d_]|[\u0300-\u036F\u0900-\u0DFF\u200C\u200D])+|\d+|[^\w\s]|_")

# Letters that OCR engines commonly emit in place of digits.
CONFUSABLE_TO_DIGIT: dict[str, str] = {
    "O": "0",
    "o": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "l": "1",
    "i": "1",
    "|": "1",
    "Z": "2",
    "z": "2",
    "S": "5",
    "s": "5",
    "B": "8",
    "g": "9",
    "q": "9",
}

_DIGITISH_TOKEN_RE = re.compile(r"(?<![^\W_])[0-9OoDQIli|ZzSsBgq]+(?:[./-][0-9OoDQIli|ZzSsBgq]+)*(?![^\W_])")


@dataclass(frozen=True, slots=True)
class Token:
    """A token with its character offsets in the source text."""

    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """Split into letter runs, digit runs and single punctuation marks, keeping offsets."""
    return [Token(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def line_starts(text: str) -> set[int]:
    """Offsets at which a new line begins (used as a token feature)."""
    starts = {0}
    for m in re.finditer(r"\n", text):
        starts.add(m.end())
    return starts


def normalise_confusables(text: str) -> str:
    """Return a same-length copy where OCR letter-for-digit confusions become digits.

    Only runs that contain at least two real digits are rewritten, so ordinary
    words such as "Blood" or "lISt" are left alone.
    """
    out = list(text)
    for m in _DIGITISH_TOKEN_RE.finditer(text):
        chunk = m.group()
        if sum(ch.isdigit() for ch in chunk) < 2:
            continue
        letters = sum(ch.isalpha() or ch == "|" for ch in chunk)
        if letters == 0 or letters > len(chunk) // 2:
            continue
        for i, ch in enumerate(chunk):
            if ch in CONFUSABLE_TO_DIGIT:
                out[m.start() + i] = CONFUSABLE_TO_DIGIT[ch]
    return "".join(out)


def shape(token: str) -> str:
    """Compressed word shape: 'Xx' for Title, 'X' for CAPS, 'd' for digits, mixed otherwise."""
    out: list[str] = []
    for ch in token:
        if ch.isupper():
            cls = "X"
        elif ch.islower():
            cls = "x"
        elif ch.isdigit():
            cls = "d"
        else:
            cls = ch
        if not out or out[-1] != cls:
            out.append(cls)
    return "".join(out)[:8]
