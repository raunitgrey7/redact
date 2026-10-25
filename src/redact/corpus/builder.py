"""Segment-based note builder: text in, exact gold spans out.

A note is assembled from literal text and PHI values. Each segment passes
through the same transformations (upper-casing, OCR corruption, hard
wrapping) before it is appended, so the span offsets recorded for PHI values
are exact by construction rather than recovered by searching afterwards.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from redact.corpus.noise import NoiseConfig, corrupt
from redact.schema import Category, Span

Value = tuple[str, Category | None]
Provider = Value | Callable[[], Value]
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_0-9]+)\}")


@dataclass(slots=True)
class NoteBuilder:
    """Accumulates segments and tracks PHI spans through all transformations."""

    rng: random.Random
    noise: NoiseConfig | None = None
    upper: bool = False
    _parts: list[str] = field(default_factory=list)
    _spans: list[Span] = field(default_factory=list)
    _length: int = 0
    _column: int = 0

    def _transform(self, text: str) -> str:
        if self.upper:
            text = text.upper()
        if self.noise is not None:
            text = corrupt(text, self.rng, self.noise)
            text = self._wrap(text)
        return text

    def _wrap(self, text: str) -> str:
        width = self.noise.wrap_width if self.noise else None
        if width is None:
            return text
        chars = list(text)
        for i, ch in enumerate(chars):
            if ch == "\n":
                self._column = 0
            elif ch == " " and self._column >= width:
                chars[i] = "\n"
                self._column = 0
            else:
                self._column += 1
        return "".join(chars)

    def add(self, text: str) -> None:
        """Append non-PHI text."""
        if not text:
            return
        text = self._transform(text)
        self._parts.append(text)
        self._length += len(text)

    def add_phi(self, text: str, category: Category) -> None:
        """Append a PHI value and record its span (trimmed of edge whitespace)."""
        text = self._transform(text)
        stripped = text.strip()
        if not stripped:
            self._parts.append(text)
            self._length += len(text)
            return
        lead = len(text) - len(text.lstrip())
        start = self._length + lead
        self._spans.append(Span(start, start + len(stripped), category))
        self._parts.append(text)
        self._length += len(text)

    def fill(self, template: str, values: dict[str, Provider]) -> None:
        """Expand ``{key}`` placeholders; PHI values become spans, others plain text."""
        pos = 0
        for m in _PLACEHOLDER_RE.finditer(template):
            self.add(template[pos : m.start()])
            provider = values[m.group(1)]
            text, category = provider() if callable(provider) else provider
            if category is None:
                self.add(text)
            else:
                self.add_phi(text, category)
            pos = m.end()
        self.add(template[pos:])

    def build(self) -> tuple[str, list[Span]]:
        text = "".join(self._parts)
        return text, sorted(self._spans)
