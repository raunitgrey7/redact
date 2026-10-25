"""OCR-style corruption applied per text segment so that offsets stay exact.

Rates are per character. The substitution table follows the common OCR
confusions (0/O, 1/l/I, 5/S, 8/B, 2/Z, rn/m is deliberately excluded because
it changes length and would break the 1:1 confusable normalisation used by
the rule engine).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

OCR_SUBSTITUTIONS: dict[str, str] = {
    "0": "O",
    "O": "0",
    "1": "l",
    "l": "1",
    "I": "1",
    "5": "S",
    "S": "5",
    "8": "B",
    "B": "8",
    "2": "Z",
    "Z": "2",
    "e": "c",
    "c": "e",
    "a": "o",
    "u": "v",
    "n": "h",
    "t": "f",
    "g": "q",
    "m": "n",
    "i": "l",
}


@dataclass(frozen=True, slots=True)
class NoiseConfig:
    """Per-character corruption rates and the hard-wrap width."""

    char_rate: float = 0.015
    space_insert_rate: float = 0.004
    drop_punct_rate: float = 0.03
    case_flip_rate: float = 0.004
    wrap_width: int | None = 72


def corrupt(text: str, rng: random.Random, cfg: NoiseConfig) -> str:
    """Return a corrupted copy of ``text``. Pure function of the RNG state."""
    out: list[str] = []
    prev = ""
    for ch in text:
        r = rng.random()
        if ch.isalnum() and prev.isalnum() and r < cfg.space_insert_rate:
            out.append(" ")
        if ch in OCR_SUBSTITUTIONS and r < cfg.char_rate:
            ch = OCR_SUBSTITUTIONS[ch]
        elif ch in ",.;:" and r < cfg.drop_punct_rate:
            prev = ch
            continue
        elif ch.isalpha() and r < cfg.case_flip_rate:
            ch = ch.swapcase()
        out.append(ch)
        prev = ch
    return "".join(out)
