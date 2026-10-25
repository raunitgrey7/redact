"""Surrogate replacement: realistic fakes that keep the format of what they replace.

Every surrogate is a deterministic function of a secret, a patient key and
the original value, so the same name or date maps to the same surrogate
across all notes of one patient. Dates move by a per-patient offset so
intervals between events survive de-identification. Ages over 89 collapse
to "90+" as HIPAA Safe Harbor requires.
"""

from __future__ import annotations

import hashlib
import hmac
import random
import re
from dataclasses import dataclass, field

from redact import checksums
from redact.dates import parse_date, shift_date
from redact.lexicon import HONORIFICS, Lexicon, get_lexicon
from redact.schema import Category, Span
from redact.text import normalise_confusables

MASK_TAG = {c: f"[{c}]" for c in Category}
_HONORIFIC_SET = frozenset(h.lower() for h in HONORIFICS)
_PIN_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")
_ZIP_RE = re.compile(r"(?<!\d)\d{5}(?:-\d{4})?(?!\d)")
_UDI_RE = re.compile(r"^\(01\)(\d{14})\(21\)(.+)$")
_NUMERIC_DATE_RE = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](?:\d{4}|\d{2})\s*$")


def is_numeric_date(value: str) -> bool:
    """True for dd/mm/yyyy-shaped values whose day and month order is a matter of convention."""
    return _NUMERIC_DATE_RE.match(normalise_confusables(value)) is not None


@dataclass(slots=True)
class Replacement:
    """One substitution: original offsets, category and the surrogate text."""

    start: int
    end: int
    category: Category
    surrogate: str
    shifted: bool | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "category": str(self.category),
            "surrogate": self.surrogate,
        }


@dataclass(slots=True)
class _Context:
    key: str
    day_first: bool = True
    token_map: dict[str, str] = field(default_factory=dict)
    cache: dict[tuple[Category, str], tuple[str, bool | None]] = field(default_factory=dict)


def _match_case(template: str, value: str) -> str:
    if template.isupper():
        return value.upper()
    if template.islower():
        return value.lower()
    return value


class SurrogateEngine:
    """Deterministic, format-preserving surrogates with per-patient date shifting."""

    def __init__(
        self,
        secret: str,
        lexicon: Lexicon | None = None,
        day_first: bool = True,
        shift_days: tuple[int, int] = (30, 365),
    ) -> None:
        self.secret = secret.encode()
        self.lex = lexicon or get_lexicon()
        self.day_first = day_first
        self.shift_days = shift_days
        self._firsts = sorted(set(self.lex.first_names["indian"] + self.lex.first_names["western"]))
        self._lasts = sorted(set(self.lex.last_names["indian"] + self.lex.last_names["western"]))
        self._indian_first = frozenset(n.lower() for n in self.lex.first_names["indian"]) | frozenset(
            n.lower() for n in self.lex.last_names["indian"]
        )

        self._first_set = frozenset(n.lower() for n in self._firsts)
        self._last_set = frozenset(n.lower() for n in self._lasts)

    # Key derivation and seeded randomness.
    def _digest(self, *parts: str) -> bytes:
        return hmac.new(self.secret, "\x1f".join(parts).encode(), hashlib.sha256).digest()

    def _rng(self, ctx: _Context, *parts: str) -> random.Random:
        return random.Random(int.from_bytes(self._digest(ctx.key, *parts)[:8], "big"))

    def day_offset(self, patient_key: str) -> int:
        """Signed shift in days for this patient, never zero, magnitude within ``shift_days``."""
        digest = self._digest("shift", patient_key)
        lo, hi = self.shift_days
        magnitude = lo + int.from_bytes(digest[:4], "big") % (hi - lo + 1)
        return magnitude if digest[4] % 2 == 0 else -magnitude

    def note_day_first(self, date_texts: list[str]) -> bool:
        """Numeric date order for one note: majority of unambiguous dates, else the configured default."""
        votes = 0
        for value in date_texts:
            m = _NUMERIC_DATE_RE.match(normalise_confusables(value))
            if m is None:
                continue
            a, b = int(m.group(1)), int(m.group(2))
            votes += 1 if a > 12 >= b else -1 if b > 12 >= a else 0
        return self.day_first if votes == 0 else votes > 0

    @staticmethod
    def derive_patient_key(text: str, spans: list[Span]) -> str:
        """Prefer an MRN, then a national id, then a hash of the note itself."""
        for category in (Category.MRN, Category.NATIONAL_ID):
            for s in sorted(spans):
                if s.category == category:
                    return text[s.start : s.end]
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    # Public entry point.
    def replace(
        self, text: str, spans: list[Span], patient_key: str | None = None, mode: str = "surrogate"
    ) -> tuple[str, list[Replacement]]:
        """Return the redacted text and the replacements made, in document order."""
        key = patient_key or self.derive_patient_key(text, spans)
        ctx = _Context(
            key, self.note_day_first([text[s.start : s.end] for s in spans if s.category is Category.DATE])
        )
        replacements: list[Replacement] = []
        for span in sorted(spans):
            original = text[span.start : span.end]
            if mode == "mask":
                surrogate, shifted = MASK_TAG[span.category], None
            elif mode == "hash":
                surrogate, shifted = f"[{span.category}:{self._digest(key, original).hex()[:10]}]", None
            else:
                surrogate, shifted = self.surrogate(ctx, span.category, original)
            replacements.append(Replacement(span.start, span.end, span.category, surrogate, shifted))
        pieces: list[str] = []
        cursor = 0
        for rep in replacements:
            pieces.append(text[cursor : rep.start])
            pieces.append(rep.surrogate)
            cursor = rep.end
        pieces.append(text[cursor:])
        return "".join(pieces), replacements

    def surrogate(self, ctx: _Context, category: Category, original: str) -> tuple[str, bool | None]:
        cache_key = (category, original)
        if cache_key in ctx.cache:
            return ctx.cache[cache_key]
        shifted: bool | None = None
        if category is Category.DATE:
            value, shifted = self._date(ctx, original)
        elif category is Category.NAME:
            value = self._name(ctx, original)
        elif category is Category.AGE:
            value = "90+"
        elif category is Category.EMAIL:
            value = self._email(ctx, original)
        elif category is Category.URL:
            value = self._url(ctx, original)
        elif category is Category.IP:
            value = f"203.0.113.{self._rng(ctx, 'ip', original).randint(1, 254)}"
        elif category is Category.ADDRESS:
            value = self._address(ctx, original)
        elif category is Category.PHONE:
            value = self._phone(ctx, original)
        else:
            value = self._identifier(ctx, category, original)
        ctx.cache[cache_key] = (value, shifted)
        return value, shifted

    # Category-specific generators.
    def _date(self, ctx: _Context, original: str) -> tuple[str, bool]:
        parsed = parse_date(normalise_confusables(original), day_first=ctx.day_first)
        if parsed is None:
            return MASK_TAG[Category.DATE], False
        return _match_case(original, shift_date(parsed, self.day_offset(ctx.key))), True

    def _name_token(self, ctx: _Context, token: str, position: str, indian: bool) -> str:
        """Map one name token; the pool depends on the token itself first, so the mapping is position free."""
        low = token.lower()
        if low in ctx.token_map:
            return _match_case(token, ctx.token_map[low])
        if low in self._last_set and low not in self._first_set:
            position = "last"
        elif low in self._first_set and low not in self._last_set:
            position = "first"
        if low in self._indian_first:
            indian = True
        elif low in self._first_set or low in self._last_set:
            indian = False
        pool_all = self._lasts if position == "last" else self._firsts
        pool = [n for n in pool_all if (n.lower() in self._indian_first) == indian] or pool_all
        rng = self._rng(ctx, "name", low)
        choice = rng.choice(pool)
        if choice.lower() == low:
            choice = pool[(pool.index(choice) + 1) % len(pool)]
        ctx.token_map[low] = choice
        return _match_case(token, choice)

    def _name(self, ctx: _Context, original: str) -> str:
        parts = re.findall(r"[A-Za-z][A-Za-z'\-]*\.?|,|\s+", original)
        words = [p for p in parts if p.strip() and p != ","]
        indian = any(w.lower().rstrip(".") in self._indian_first for w in words)
        formal = "," in parts
        name_words = [w for w in words if w.lower().rstrip(".") not in _HONORIFIC_SET]
        out: list[str] = []
        index = 0
        for part in parts:
            if not part.strip() or part == ",":
                out.append(part)
                continue
            if part.lower().rstrip(".") in _HONORIFIC_SET:
                out.append(part)
                continue
            if formal:
                position = "last" if index == 0 else "first"
            else:
                position = "last" if index == len(name_words) - 1 and len(name_words) > 1 else "first"
                if len(name_words) == 1 and part.lower() in self.lex.known_last:
                    position = "last"
            core = part.rstrip(".")
            if len(core) == 1:
                mapped = self._name_token(ctx, core, position, indian)
                out.append(mapped[0] + ("." if part.endswith(".") else ""))
            else:
                out.append(
                    self._name_token(ctx, core, position, indian) + ("." if part.endswith(".") else "")
                )
            index += 1
        return "".join(out)

    def _email(self, ctx: _Context, original: str) -> str:
        local, _, domain = original.partition("@")
        tld = domain.rsplit(".", 1)[-1] if "." in domain else "com"
        rng = self._rng(ctx, "email", original.lower())
        new_local = (
            f"{rng.choice(self._firsts).lower()}.{rng.choice(self._lasts).lower()}{rng.randint(1, 99)}"
        )
        return _match_case(local, f"{new_local}@example.{tld.lower()}")

    def _url(self, ctx: _Context, original: str) -> str:
        token = self._digest(ctx.key, "url", original).hex()[:10]
        prefix = "www." if original.lower().startswith("www.") else "https://"
        return _match_case(original, f"{prefix}example.invalid/{token}")

    def _phone(self, ctx: _Context, original: str) -> str:
        rng = self._rng(ctx, "phone", original)
        prefix_match = re.match(r"^\+\d{1,2}", original)
        keep_until = prefix_match.end() if prefix_match else 0
        out: list[str] = []
        first_national_digit = True
        for i, ch in enumerate(original):
            if ch.isdigit() and i >= keep_until:
                if first_national_digit and ch in "6789":
                    out.append(rng.choice("6789"))
                elif first_national_digit and ch == "0":
                    out.append("0")
                else:
                    out.append(rng.choice("0123456789"))
                first_national_digit = False
            else:
                out.append(ch)
        return "".join(out)

    def _identifier(self, ctx: _Context, category: Category, original: str) -> str:
        """Replace digits, keep letters and separators, then repair any check digit."""
        rng = self._rng(ctx, str(category), original)
        udi = _UDI_RE.match(original)
        if udi is not None:
            body = udi.group(1)[:13]
            gtin = "".join(rng.choice("0123456789") for _ in body)
            serial = "".join(rng.choice("0123456789") if ch.isdigit() else ch for ch in udi.group(2))
            return f"(01){gtin}{checksums.gs1_check_digit(gtin)}(21){serial}"
        chars = [rng.choice("0123456789") if ch.isdigit() else ch for ch in original]
        value = "".join(chars)
        digits = checksums.digits_only(value)
        if category is Category.NATIONAL_ID and len(digits) == 12:
            value = _replace_last_digit(value, checksums.verhoeff_check_digit(digits[:-1]))
        elif category is Category.NATIONAL_ID and re.fullmatch(r"\d{3}[- ]\d{2}[- ]\d{4}", value):
            value = "9" + value[1:]
        elif category is Category.MRN and re.fullmatch(r"MR\d{9}", value):
            value = _replace_last_digit(value, checksums.luhn_check_digit(digits[:-1]))
        elif category is Category.VEHICLE and len(value) == 17:
            value = value[:8] + checksums.vin_check_digit(value) + value[9:]
        elif category is Category.LICENSE and re.fullmatch(r"[12]\d{9}", value):
            value = value[:9] + checksums.npi_check_digit(value[:9])
        elif category is Category.LICENSE and re.fullmatch(r"[A-Z]{2}\d{7}", value):
            value = value[:8] + checksums.dea_check_digit(value[2:8])
        return value

    def _address(self, ctx: _Context, original: str) -> str:
        """Swap the city for another of the same region style, re-draw numbers, keep the layout."""
        rng = self._rng(ctx, "address", original)
        indian = bool(_PIN_RE.search(original)) or any(
            c.name.lower() in original.lower() for c in self.lex.cities["indian"]
        )
        cities = self.lex.cities["indian" if indian else "western"]
        value = original
        for city in sorted(cities, key=lambda c: len(c.name), reverse=True):
            pattern = re.compile(rf"(?<![A-Za-z]){re.escape(city.name)}(?![A-Za-z])", re.I)
            if pattern.search(value):
                new_city = rng.choice([c for c in cities if c.name.lower() != city.name.lower()])
                value = pattern.sub(lambda m, n=new_city.name: _match_case(m.group(), n), value, count=1)
                if city.region != new_city.region:
                    value = re.sub(
                        rf"(?<![A-Za-z]){re.escape(city.region)}(?![A-Za-z])",
                        lambda m, r=new_city.region: _match_case(m.group(), r),
                        value,
                        flags=re.I,
                    )
                break
        value = re.sub(
            r"\d+",
            lambda m: rng.choice("123456789") + "".join(rng.choice("0123456789") for _ in m.group()[1:]),
            value,
        )
        streets = self.lex.streets["indian" if indian else "western"]
        words = value.split(" ")
        for i, word in enumerate(words[: max(1, len(words) // 2)]):
            core = word.strip(",")
            if (
                core.istitle()
                and core.lower() not in self.lex.street_suffixes
                and core.lower() not in self.lex.city_names
                and core.lower() not in {"flat", "apt", "plot", "house", "h.no."}
                and len(core) > 2
            ):
                replacement = rng.choice(streets).split()[0]
                words[i] = word.replace(core, _match_case(core, replacement), 1)
                break
        return " ".join(words)


def _replace_last_digit(value: str, digit: str) -> str:
    idx = max(i for i, ch in enumerate(value) if ch.isdigit())
    return value[:idx] + digit + value[idx + 1 :]
