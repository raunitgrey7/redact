"""The detector protocol shared by the rules, the CRF and the optional spaCy model."""

from __future__ import annotations

from typing import Protocol

from redact.schema import Span


class Detector(Protocol):
    """Anything that turns text into candidate PHI spans."""

    name: str

    def detect(self, text: str) -> list[Span]: ...
