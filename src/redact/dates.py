"""Date rendering, parsing and shifting shared by the generator and the surrogate engine.

The generator renders dates in the styles listed here, and the surrogate
engine parses the same styles back so a shifted date can be written in the
format it was found in. Keeping both directions in one module means a new
style only has to be added once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from redact.lexicon import MONTHS

_MONTH_INDEX = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
_MONTH_INDEX.update({m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)})
_MONTH_INDEX["sept"] = 9

# Styles the generator can emit. ``numeric`` styles are ambiguous in day/month
# order, which is why ``parse_date`` takes a ``day_first`` preference.
STYLES: tuple[str, ...] = (
    "dmy_slash",
    "mdy_slash",
    "iso",
    "dmy_dot",
    "dmy_dash",
    "dmy_slash_short",
    "mdy_slash_short",
    "d_mon_y",
    "d_month_y",
    "month_d_y",
    "mon_d_y",
    "d_mon_dash",
    "dth_month_y",
    "d_mon",
    "month_d",
    "month_y",
    "mon_y",
)
INDIAN_STYLES: tuple[str, ...] = tuple(s for s in STYLES if not s.startswith("mdy") and s != "month_d_y")
WESTERN_STYLES: tuple[str, ...] = tuple(s for s in STYLES if not s.startswith("dmy") or s == "dmy_slash")
PARTIAL_STYLES: frozenset[str] = frozenset({"d_mon", "month_d", "month_y", "mon_y"})


def _ordinal(day: int) -> str:
    if 10 <= day % 100 <= 20:
        return f"{day}th"
    return f"{day}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th') }"


def render_date(d: date, style: str, pad: bool = True) -> str:
    """Render ``d`` in one of the supported styles."""
    dd = f"{d.day:02d}" if pad else str(d.day)
    mm = f"{d.month:02d}" if pad else str(d.month)
    yyyy = str(d.year)
    yy = f"{d.year % 100:02d}"
    mon = MONTHS[d.month - 1][:3]
    month = MONTHS[d.month - 1]
    table = {
        "dmy_slash": f"{dd}/{mm}/{yyyy}",
        "mdy_slash": f"{mm}/{dd}/{yyyy}",
        "iso": f"{yyyy}-{d.month:02d}-{d.day:02d}",
        "dmy_dot": f"{dd}.{mm}.{yyyy}",
        "dmy_dash": f"{dd}-{mm}-{yyyy}",
        "dmy_slash_short": f"{dd}/{mm}/{yy}",
        "mdy_slash_short": f"{mm}/{dd}/{yy}",
        "d_mon_y": f"{dd} {mon} {yyyy}",
        "d_month_y": f"{dd} {month} {yyyy}",
        "month_d_y": f"{month} {d.day}, {yyyy}",
        "mon_d_y": f"{mon} {d.day}, {yyyy}",
        "d_mon_dash": f"{dd}-{mon}-{yyyy}",
        "dth_month_y": f"{_ordinal(d.day)} {month} {yyyy}",
        "d_mon": f"{dd} {mon}",
        "month_d": f"{month} {d.day}",
        "month_y": f"{month} {yyyy}",
        "mon_y": f"{mon} {yyyy}",
    }
    return table[style]


@dataclass(frozen=True, slots=True)
class ParsedDate:
    """A parsed date plus everything needed to re-render it after shifting."""

    value: date
    style: str
    pad: bool


_MONTH_RE = r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso", re.compile(r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})$")),
    ("numeric", re.compile(r"^(?P<a>\d{1,2})(?P<sep>[/.-])(?P<b>\d{1,2})(?P=sep)(?P<y>\d{4}|\d{2})$")),
    ("dth_month_y", re.compile(rf"^(?P<d>\d{{1,2}})(?:st|nd|rd|th)\s+{_MONTH_RE}\s+(?P<y>\d{{4}})$", re.I)),
    ("d_mon_dash", re.compile(rf"^(?P<d>\d{{1,2}})-{_MONTH_RE}-(?P<y>\d{{4}})$", re.I)),
    ("d_month_y", re.compile(rf"^(?P<d>\d{{1,2}})\s+{_MONTH_RE}\.?,?\s+(?P<y>\d{{4}})$", re.I)),
    ("month_d_y", re.compile(rf"^{_MONTH_RE}\.?\s+(?P<d>\d{{1,2}}),?\s+(?P<y>\d{{4}})$", re.I)),
    ("d_mon", re.compile(rf"^(?P<d>\d{{1,2}})\s+{_MONTH_RE}\.?$", re.I)),
    ("month_d", re.compile(rf"^{_MONTH_RE}\.?\s+(?P<d>\d{{1,2}})$", re.I)),
    ("month_y", re.compile(rf"^{_MONTH_RE}\.?\s+(?P<y>\d{{4}})$", re.I)),
)


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _style_for_month_name(kind: str, mon: str) -> str:
    full = len(mon) > 4 or mon.lower() in {"june", "july"}
    if kind == "d_month_y":
        return "d_month_y" if full else "d_mon_y"
    if kind == "month_d_y":
        return "month_d_y" if full else "mon_d_y"
    if kind == "month_y":
        return "month_y" if full else "mon_y"
    return kind


def _parse_numeric(m: re.Match[str], day_first: bool) -> ParsedDate | None:
    a, b, y, sep = int(m["a"]), int(m["b"]), m["y"], m["sep"]
    year = int(y) if len(y) == 4 else (2000 + int(y) if int(y) < 50 else 1900 + int(y))
    short = len(y) == 2
    order_dmy = day_first
    if a > 12 >= b:
        order_dmy = True
    elif b > 12 >= a:
        order_dmy = False
    d, mo = (a, b) if order_dmy else (b, a)
    value = _safe_date(year, mo, d)
    if value is None:
        return None
    pad = len(m["a"]) == 2 and len(m["b"]) == 2
    if sep == "/":
        style = ("dmy_slash" if order_dmy else "mdy_slash") + ("_short" if short else "")
    elif sep == ".":
        style = "dmy_dot"
    else:
        style = "dmy_dash"
    return ParsedDate(value, style, pad)


def parse_date(text: str, day_first: bool = True, reference_year: int = 2000) -> ParsedDate | None:
    """Parse a date string in any supported style; ``None`` if it does not parse.

    Partial dates (no year) are anchored to ``reference_year`` so they can be
    shifted; they are rendered back without the year.
    """
    text = text.strip()
    for kind, pattern in _PATTERNS:
        m = pattern.match(text)
        if not m:
            continue
        if kind == "iso":
            value = _safe_date(int(m["y"]), int(m["m"]), int(m["d"]))
            return ParsedDate(value, "iso", True) if value else None
        if kind == "numeric":
            return _parse_numeric(m, day_first)
        month = _MONTH_INDEX[m["mon"].lower()]
        day = int(m["d"]) if "d" in m.groupdict() and m["d"] else 1
        year = int(m["y"]) if "y" in m.groupdict() and m["y"] else reference_year
        value = _safe_date(year, month, day)
        if value is None:
            return None
        pad = bool(m.groupdict().get("d")) and len(m["d"]) == 2
        return ParsedDate(value, _style_for_month_name(kind, m["mon"]), pad)
    return None


def shift_date(parsed: ParsedDate, days: int) -> str:
    """Shift and re-render in the original style."""
    return render_date(parsed.value + timedelta(days=days), parsed.style, parsed.pad)
