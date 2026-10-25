"""Strict-mode catch-all rules: trade over-redaction for zero leakage.

Strict mode adds three things on top of the normal ensemble: a lower
acceptance floor for every detector, marginal-probability candidates from
the CRF, and the catch-all rules in this module. The catch-alls flag digit
runs, upper-case letter-digit codes, date-shaped fragments, contact-shaped
tokens and runs of capitalised words that never occurred outside PHI in the
training split. After fusion, ``expand_spans`` grows accepted spans over
adjacent fragments (initials, OCR-split pieces, ordinal day fragments). On the
synthetic corpus the non-PHI vocabulary is closed, so the measured
over-redaction cost is a lower bound on what messier real text would show.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

from redact.detectors.rules import MONTH, NAME_STOP
from redact.lexicon import Lexicon, get_lexicon
from redact.schema import Category, Note, Span
from redact.text import Token, normalise_confusables, tokenize

CATCH_ALL_CONFIDENCE = 0.3
_DIGIT_RUN_RE = re.compile(r"(?<![\d\-/.])(?:\d(?:[\d\-/.()+]|\s(?=\d)){3,}\d|\d{5,})")
_ALNUM_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=(?:[A-Z\-/()]*\d){3})(?=[0-9\-/()]*[A-Z])[A-Z0-9(][A-Z0-9\-/()]{5,}(?![A-Za-z0-9])"
)
_MONTH_ADJ_RE = re.compile(
    rf"(?:\d{{1,2}}(?:st|nd|rd|th)?[ \n]+{MONTH}(?:[ \n,]+\d{{1,4}})?|{MONTH}[ \n,]+\d{{1,4}})(?!\w)"
)
_CONTACT_RE = re.compile(r"(?<!\S)\S{0,80}(?:@|https?://|www\.)\S{0,200}", re.I)
_ORDINAL_FRAGMENT_RE = re.compile(r"^[\dlIOSZB]{1,2}(?:st|nd|rd|th)?$", re.I)
_SHORT_CONFUSABLE_RE = re.compile(r"^[\dlIOSZB]{1,4}$")
_GLUE = frozenset({"'", "-", ".", "’"})


class SafeVocabulary:
    """Lowercase tokens that occurred outside PHI spans in training, plus the static lexicons."""

    def __init__(self, words: Iterable[str]) -> None:
        self.words: frozenset[str] = frozenset(words)

    def __contains__(self, word: str) -> bool:
        return word.lower() in self.words

    def __len__(self) -> int:
        return len(self.words)

    @classmethod
    def from_notes(cls, notes: list[Note], lexicon: Lexicon | None = None) -> SafeVocabulary:
        lex = lexicon or get_lexicon()
        words: set[str] = set(lex.clinical_set | lex.drug_set | lex.months | lex.honorifics)
        words.update(w.lower() for h in lex.hospitals for w in re.findall(r"[A-Za-z']+", h))
        for note in notes:
            spans = sorted(note.spans)
            for tok in tokenize(note.text):
                if tok.text.isalpha() and not any(s.start <= tok.start and tok.end <= s.end for s in spans):
                    words.add(tok.text.lower())
        return cls(words)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted(self.words)) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> SafeVocabulary:
        return cls(json.loads(path.read_text(encoding="utf-8")))


def _capitalised(tok: Token) -> bool:
    w = tok.text
    return len(w) >= 2 and w.isalpha() and (w[0].isupper() or w.isupper())


def _unknown(tok: Token, vocab: SafeVocabulary) -> bool:
    return tok.text.isalpha() and tok.text not in vocab


class StrictRules:
    """Catch-all candidates; every span carries the same low confidence."""

    name = "strict"

    def __init__(self, vocab: SafeVocabulary) -> None:
        self.vocab = vocab

    def detect(self, text: str) -> list[Span]:
        norm = normalise_confusables(text)
        out: list[Span] = []
        for m in _DIGIT_RUN_RE.finditer(norm):
            start, end = m.start(), m.end()
            while end > start and norm[end - 1] in " ()":
                end -= 1
            if sum(ch.isdigit() for ch in norm[start:end]) >= 5:
                out.append(Span(start, end, Category.OTHER_ID, CATCH_ALL_CONFIDENCE, "strict:digits"))
        out += [
            Span(m.start(), m.end(), Category.OTHER_ID, CATCH_ALL_CONFIDENCE, "strict:code")
            for m in _ALNUM_CODE_RE.finditer(norm)
        ]
        out += [
            Span(m.start(), m.end(), Category.DATE, CATCH_ALL_CONFIDENCE, "strict:month")
            for m in _MONTH_ADJ_RE.finditer(norm)
        ]
        for m in _CONTACT_RE.finditer(text):
            cat = Category.EMAIL if "@" in m.group() else Category.URL
            out.append(Span(m.start(), m.end(), cat, CATCH_ALL_CONFIDENCE, "strict:contact"))
        out += self._unknown_runs(text)
        return out

    def _unknown_runs(self, text: str) -> list[Span]:
        """Runs of unknown alphabetic tokens (plus glue and initials) that contain a capitalised word."""
        tokens = tokenize(text)
        out: list[Span] = []
        run: list[Token] = []

        def flush() -> None:
            while run and run[0].text in _GLUE:
                run.pop(0)
            while run and run[-1].text in _GLUE:
                run.pop()
            if run and any(_capitalised(t) and _unknown(t, self.vocab) for t in run):
                out.append(
                    Span(
                        run[0].start, run[-1].end, Category.NAME, CATCH_ALL_CONFIDENCE, "strict:unknown_word"
                    )
                )
            run.clear()

        for tok in tokens:
            gap = text[run[-1].end : tok.start] if run else ""
            joinable = bool(run) and len(gap) <= 2 and "\n\n" not in gap
            member = (
                _unknown(tok, self.vocab)
                or (tok.text.isupper() and len(tok.text) == 1)
                or (tok.text in _GLUE and not gap)
            )
            if member and joinable:
                run.append(tok)
            else:
                flush()
                if member and tok.text not in _GLUE:
                    run.append(tok)
        flush()
        return out


_WORD_RE = re.compile(r"\S+")
_NAME_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")


def _core(word: str) -> str:
    return word.strip(",.;:()[]'\"")


def _absorbable_name(word: str, vocab: SafeVocabulary) -> bool:
    """Capitalised words, initials and unknown lowercase fragments; never labels or sentence ends."""
    core = _core(word)
    if word.endswith(":") or not _NAME_WORD_RE.fullmatch(core) or core.lower() in NAME_STOP:
        return False
    if word.endswith(".") and not (len(core) == 1 and core.isupper()):
        return False
    plain = core.replace("'", "").replace("\u2019", "").replace("-", "")
    return core[0].isupper() or (len(core) >= 2 and core.isalpha() and plain not in vocab)


def expand_spans(text: str, spans: list[Span], vocab: SafeVocabulary) -> list[Span]:
    """Grow accepted spans over neighbouring words that are likely part of the same PHI value.

    Works on whitespace-delimited words rather than tokens, so "1st", "D'Souza" or "Mishra," are
    judged whole. NAME spans absorb capitalised or unknown words (across a comma for "Last, First"),
    DATE spans absorb an ordinal day fragment on the left and a short confusable fragment on the right,
    EMAIL spans absorb a short alphabetic fragment split off by OCR on the left.
    """
    words = [(m.start(), m.end(), m.group()) for m in _WORD_RE.finditer(text)]
    by_start = {s: i for i, (s, _, _) in enumerate(words)}
    by_end = {e: i for i, (_, e, _) in enumerate(words)}
    out: list[Span] = []
    for span in spans:
        start, end = span.start, span.end
        if span.category is Category.NAME:
            start = _grow_left(
                text, words, by_end, start, lambda w: _absorbable_name(w, vocab), allow_comma=True
            )
            end = _grow_right(
                text, words, by_start, end, lambda w: _absorbable_name(w, vocab), allow_comma=True
            )
        elif span.category is Category.DATE:
            start = _grow_left(
                text, words, by_end, start, lambda w: bool(_ORDINAL_FRAGMENT_RE.match(_core(w))), max_gap=1
            )
            end = _grow_right(
                text,
                words,
                by_start,
                end,
                lambda w: bool(_SHORT_CONFUSABLE_RE.fullmatch(_core(w))),
                max_gap=1,
            )
        elif span.category is Category.EMAIL:
            start = _grow_left(
                text, words, by_end, start, lambda w: _core(w).isalpha() and len(_core(w)) <= 3, max_gap=1
            )
        out.append(Span(start, end, span.category, span.confidence, span.source))
    return _merge_overlaps(out)


def _gap_ok(gap: str, max_gap: int, allow_comma: bool) -> bool:
    if gap.count("\n") > 1:
        return False
    if allow_comma and gap.startswith(","):
        gap = gap[1:]
    return len(gap) <= max_gap and gap.strip(" \n") == ""


def _core_bounds(word: str) -> tuple[int, int]:
    """Offsets of the word without surrounding punctuation."""
    core = _core(word)
    lead = word.index(core) if core else 0
    return lead, lead + len(core)


def _grow_left(
    text: str,
    words: list[tuple[int, int, str]],
    by_end: dict[int, int],
    start: int,
    ok: object,
    max_gap: int = 2,
    allow_comma: bool = False,
) -> int:
    while True:
        cursor = start
        while cursor > 0 and text[cursor - 1] in " \n":
            cursor -= 1
        i = by_end.get(cursor)
        if i is None or not _gap_ok(text[cursor:start], max_gap, False):
            return start
        word = words[i][2]
        if word.endswith(",") and not allow_comma or not ok(word):  # type: ignore[operator]
            return start
        start = words[i][0] + _core_bounds(word)[0]


def _grow_right(
    text: str,
    words: list[tuple[int, int, str]],
    by_start: dict[int, int],
    end: int,
    ok: object,
    max_gap: int = 2,
    allow_comma: bool = False,
) -> int:
    while True:
        cursor = end
        if allow_comma and cursor < len(text) and text[cursor] == ",":
            cursor += 1
        while cursor < len(text) and text[cursor] in " \n":
            cursor += 1
        j = by_start.get(cursor)
        if j is None or not _gap_ok(text[end:cursor], max_gap, allow_comma) or not ok(words[j][2]):  # type: ignore[operator]
            return end
        end = words[j][0] + _core_bounds(words[j][2])[1]


def _merge_overlaps(spans: list[Span]) -> list[Span]:
    merged: list[Span] = []
    for span in sorted(spans):
        if merged and span.start < merged[-1].end:
            prev = merged[-1]
            merged[-1] = Span(
                prev.start,
                max(prev.end, span.end),
                prev.category,
                max(prev.confidence, span.confidence),
                prev.source,
            )
        else:
            merged.append(span)
    return merged
