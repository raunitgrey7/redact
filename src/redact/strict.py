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
from collections.abc import Callable, Iterable
from pathlib import Path

from redact.detectors.rules import MONTH, NAME_STOP
from redact.lexicon import Lexicon, get_lexicon
from redact.schema import Category, Note, Span
from redact.text import Token, normalise_confusables, tokenize

CATCH_ALL_CONFIDENCE = 0.3
_DIGIT_RUN_RE = re.compile(r"(?<!\d)(?:\d(?:[\d\-/.()+]|\s(?=\d)){3,}\d|\d{5,})")
_ALNUM_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=(?:[A-Z\-/()]*\d){3})(?=[0-9\-/()]*[A-Z])[A-Z0-9(][A-Z0-9\-/()]{5,}(?![A-Za-z0-9])"
)
_MONTH_ADJ_RE = re.compile(
    rf"(?:\d{{1,2}}(?:st|nd|rd|th)?[ \n]+{MONTH}(?:[ \n,]+\d{{1,4}})?|{MONTH}[ \n,]+\d{{1,4}})(?!\w)"
)
# OCR splits a domain ending ("comcast.ne f") or a month ("30 Ja h"); strict mode covers both shapes.
_SPLIT_TLD_RE = re.compile(r"(?<!\S)\S+@\S+\.[A-Za-z]{1,3} [a-z]{1,2}(?=[\n.,;]|$)")
_FUZZY_MONTH_RE = re.compile(
    r"(?<!\d)\d{1,2}(?:st|nd|rd|th)?[ \n]+(?i:ja|fe|ma|ap|ju|au|se|oc|no|de)[A-Za-z]{0,7}(?: [a-z])?(?![A-Za-z])"
)
_CONTACT_RE = re.compile(r"(?<!\S)\S{0,80}(?:@|https?://|www\.)\S{0,200}", re.I)
_ORDINAL_FRAGMENT_RE = re.compile(r"^[\dlIOSZB]{1,2}(?:st|nd|rd|th)?$", re.I)
_SHORT_CONFUSABLE_RE = re.compile(r"^[\dlIOSZB]{1,4}$")
_WORD_RE = re.compile(r"\S+")
_NAME_WORD_RE = re.compile(r"(?=[A-Za-z0-9'’\-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9'’\-]*")
_GLUE = frozenset({"'", "-", ".", "’"})
Word = tuple[int, int, str]
WordTest = Callable[[str, str], bool]
_ID_CATEGORIES = frozenset(
    {
        Category.MRN,
        Category.NATIONAL_ID,
        Category.HEALTH_PLAN,
        Category.ACCOUNT,
        Category.LICENSE,
        Category.VEHICLE,
        Category.DEVICE,
        Category.OTHER_ID,
        Category.PHONE,
    }
)


class SafeVocabulary:
    """Lowercase tokens that occurred outside PHI spans in clean training notes, plus the static lexicons.

    OCR-layout notes are skipped on purpose: their corrupted fragments ("ov", "Pollcy", "bose" from
    "base") would otherwise count as known words and stop strict mode from absorbing them.
    """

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
            if note.fmt == "ocr":
                continue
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
        out += [
            Span(m.start(), m.end(), Category.DATE, CATCH_ALL_CONFIDENCE, "strict:fuzzy_month")
            for m in _FUZZY_MONTH_RE.finditer(norm)
        ]
        out += [
            Span(m.start(), m.end(), Category.EMAIL, CATCH_ALL_CONFIDENCE, "strict:split_tld")
            for m in _SPLIT_TLD_RE.finditer(text)
        ]
        for m in _CONTACT_RE.finditer(text):
            cat = Category.EMAIL if "@" in m.group() else Category.URL
            out.append(Span(m.start(), m.end(), cat, CATCH_ALL_CONFIDENCE, "strict:contact"))
        out += self._unknown_runs(text)
        return out

    def _unknown_runs(self, text: str) -> list[Span]:
        """Runs of unknown alphabetic tokens (plus glue and initials) anchored by an unknown word.

        The anchor is a capitalised unknown word or any unknown word of three or more letters. A run
        of an initial plus an unknown fragment ("K odam") also counts, since OCR often splits a name
        that way.
        """
        tokens = tokenize(text)
        out: list[Span] = []
        run: list[Token] = []

        def flush() -> None:
            while run and run[0].text in _GLUE:
                run.pop(0)
            while run and run[-1].text in _GLUE:
                run.pop()
            # Allowlist policy: any unknown word of three or more letters is redacted, whatever its case,
            # because OCR lowercases names ("mittal") and turns letters into digits ("5unil").
            anchored = any(_unknown(t, self.vocab) and (_capitalised(t) or len(t.text) >= 3) for t in run)
            has_initial = any(len(t.text) == 1 and t.text.isupper() for t in run)
            initial_pair = len(run) >= 2 and has_initial and any(_unknown(t, self.vocab) for t in run)
            if run and (anchored or initial_pair):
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


def _core(word: str) -> str:
    return word.strip(",.;:()[]'\"")


def _core_bounds(word: str) -> tuple[int, int]:
    """Offsets of the word without surrounding punctuation."""
    core = _core(word)
    lead = word.index(core) if core else 0
    return lead, lead + len(core)


def _absorbable_name(word: str, following: str, vocab: SafeVocabulary) -> bool:
    """Initials, unknown words and ambiguous surnames; never labels, stop words or known vocabulary.

    A surname that is also an ordinary word ("Ward", "Grant") counts when capitalised and not followed
    by a digit, which separates "Dr. Jessica Ward" from "Ward 7". Crossing a comma (marked by a
    leading or trailing comma on ``word``) needs a capitalised word, as in "Wells, Jennifer".
    """
    core = _core(word)
    if word.endswith(":") or not _NAME_WORD_RE.fullmatch(core):
        return False
    crosses_comma = word.startswith(",") or word.endswith(",")
    if len(core) == 1 and core.isupper():
        return True
    if len(core) == 1 and core.isalpha() and core.lower() not in {"a", "i"} and not crosses_comma:
        return True  # a letter split off a name by OCR ("Bos c")
    plain = core.replace("'", "").replace("\u2019", "").replace("-", "")
    capitalised = core[0].isupper()
    ambiguous = (
        capitalised and core.lower() in get_lexicon().ambiguous_surnames and not following[:1].isdigit()
    )
    if core.lower() in NAME_STOP and not ambiguous:
        return False
    if plain in vocab and not ambiguous:
        return False
    if (crosses_comma or word.endswith(".")) and not capitalised:
        return False
    return capitalised or len(core) >= 2


def _id_fragment(word: str, vocab: SafeVocabulary) -> bool:
    """A short alphanumeric piece split off an identifier by OCR: a lone character or an unknown code."""
    core = _core(word)
    if not core.isalnum() or len(core) > 4:
        return False
    if len(core) == 1:
        return core.isupper() or core.isdigit()
    return core.lower() not in vocab and (any(ch.isdigit() for ch in core) or core.isupper())


def expand_spans(text: str, spans: list[Span], vocab: SafeVocabulary) -> list[Span]:
    """Grow accepted spans over neighbouring words that are likely part of the same PHI value.

    Works on whitespace-delimited words rather than tokens, so "1st", "D'Souza" or "Mishra," are
    judged whole. NAME spans snap to the bounds of an unknown word they start or end inside
    ("Bou1der"), then absorb capitalised or unknown neighbours (across a comma for "Last, First").
    DATE spans absorb an ordinal day fragment on the left and a short confusable fragment on the
    right. EMAIL spans absorb one unknown short fragment split off on the left. Identifier spans snap
    to whole words and absorb short alphanumeric fragments that OCR split off ("R mC/R/44491").
    """
    words: list[Word] = [(m.start(), m.end(), m.group()) for m in _WORD_RE.finditer(text)]
    by_start = {s: i for i, (s, _, _) in enumerate(words)}
    by_end = {e: i for i, (_, e, _) in enumerate(words)}
    out = [_expand_one(text, words, by_start, by_end, span, vocab) for span in spans]
    return _merge_overlaps(out)


def _expand_one(
    text: str,
    words: list[Word],
    by_start: dict[int, int],
    by_end: dict[int, int],
    span: Span,
    vocab: SafeVocabulary,
) -> Span:
    start, end = span.start, span.end
    if span.category is Category.NAME:
        start, end = _snap(words, start, end, lambda core: core not in vocab)
        name_ok: WordTest = lambda w, nxt: _absorbable_name(w, nxt, vocab)  # noqa: E731
        start = _grow_left(text, words, by_end, start, name_ok, allow_comma=True)
        end = _grow_right(text, words, by_start, end, name_ok, allow_comma=True)
    elif span.category is Category.DATE:
        start = _grow_left(
            text, words, by_end, start, lambda w, _n: bool(_ORDINAL_FRAGMENT_RE.match(_core(w))), max_gap=1
        )
        end = _grow_right(
            text,
            words,
            by_start,
            end,
            lambda w, _n: (
                bool(_SHORT_CONFUSABLE_RE.fullmatch(_core(w))) or (len(_core(w)) == 1 and _core(w).isalpha())
            ),
            max_gap=1,
        )
    elif span.category is Category.EMAIL:
        fragment: WordTest = lambda w, _n: len(_core(w)) <= 3 and _core(w).isalpha() and _core(w) not in vocab  # noqa: E731
        start = _grow_left(text, words, by_end, start, fragment, max_gap=1, steps=1)
    elif span.category in _ID_CATEGORIES:
        start, end = _snap(words, start, end, lambda _core: True)
        start = _grow_left(
            text, words, by_end, start, lambda w, _n: _id_fragment(w, vocab), max_gap=1, steps=2
        )
        end = _grow_right(
            text, words, by_start, end, lambda w, _n: _id_fragment(w, vocab), max_gap=1, steps=1
        )
    return Span(start, end, span.category, span.confidence, span.source)


def _snap(words: list[Word], start: int, end: int, accept: Callable[[str], bool]) -> tuple[int, int]:
    """Extend a span that begins or ends strictly inside a word's core to that core, when ``accept`` allows it."""
    for w_start, _w_end, word in words:
        lead, trail = _core_bounds(word)
        core_start, core_end = w_start + lead, w_start + trail
        if not (core_start < start < core_end or core_start < end < core_end):
            continue
        core = _core(word)
        if core and any(ch.isalnum() for ch in core) and accept(core):
            start, end = min(start, core_start), max(end, core_end)
    return start, end


def _gap_ok(gap: str, max_gap: int, allow_comma: bool) -> bool:
    if gap.count("\n") > 1:
        return False
    if allow_comma and gap.startswith(","):
        gap = gap[1:]
    return len(gap) <= max_gap and gap.strip(" \n") == ""


def _grow_left(
    text: str,
    words: list[Word],
    by_end: dict[int, int],
    start: int,
    ok: WordTest,
    max_gap: int = 2,
    allow_comma: bool = False,
    steps: int = 50,
) -> int:
    for _ in range(steps):
        cursor = start
        while cursor > 0 and text[cursor - 1] in " \n":
            cursor -= 1
        i = by_end.get(cursor)
        if i is None or not _gap_ok(text[cursor:start], max_gap, False):
            return start
        word = words[i][2]
        following = words[i + 1][2] if i + 1 < len(words) else ""
        if (word.endswith(",") and not allow_comma) or not ok(word, following):
            return start
        start = words[i][0] + _core_bounds(word)[0]
    return start


def _grow_right(
    text: str,
    words: list[Word],
    by_start: dict[int, int],
    end: int,
    ok: WordTest,
    max_gap: int = 2,
    allow_comma: bool = False,
    steps: int = 50,
) -> int:
    for _ in range(steps):
        cursor = end
        if allow_comma and cursor < len(text) and text[cursor] == ",":
            cursor += 1
        while cursor < len(text) and text[cursor] in " \n":
            cursor += 1
        j = by_start.get(cursor)
        gap = text[end:cursor]
        if j is None or not _gap_ok(gap, max_gap, allow_comma):
            return end
        following = words[j + 1][2] if j + 1 < len(words) else ""
        if not ok(("," if "," in gap else "") + words[j][2], following):
            return end
        end = words[j][0] + _core_bounds(words[j][2])[1]
    return end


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
