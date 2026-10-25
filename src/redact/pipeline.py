"""The Redactor: detectors in, fused spans out, surrogates applied.

This is the single object the CLI, the API and the benchmark share, so every
entry point measures and serves exactly the same behaviour.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from redact.detectors.crf import CRFDetector
from redact.detectors.rules import RuleDetector
from redact.detectors.spacy_ner import SpacyDetector
from redact.detectors.spacy_ner import available as spacy_available
from redact.ensemble import EnsembleConfig, fuse
from redact.schema import Category, Span
from redact.strict import SafeVocabulary, StrictRules, expand_spans
from redact.surrogate import Replacement, SurrogateEngine

log = logging.getLogger("redact.pipeline")
ALL_DETECTORS: frozenset[str] = frozenset({"rules", "crf", "spacy"})
DEFAULT_DETECTORS: frozenset[str] = frozenset({"rules", "crf"})
MODES: tuple[str, ...] = ("surrogate", "mask", "hash")


@dataclass(slots=True)
class RedactionResult:
    """Redacted text with the spans (original offsets) and replacements that produced it."""

    text: str
    spans: list[Span]
    replacements: list[Replacement]
    patient_key: str
    mode: str
    strict: bool

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.spans:
            out[str(s.category)] = out.get(str(s.category), 0) + 1
        return dict(sorted(out.items()))


class Redactor:
    """Detect, fuse and replace. ``use`` restricts which detector families contribute."""

    def __init__(
        self,
        rules: RuleDetector,
        crf: CRFDetector | None,
        spacy: SpacyDetector | None,
        config: EnsembleConfig,
        surrogates: SurrogateEngine,
        vocab: SafeVocabulary | None,
    ) -> None:
        self.rules = rules
        self.crf = crf
        self.spacy = spacy
        self.config = config
        self.surrogates = surrogates
        self.vocab = vocab
        self.strict_rules = StrictRules(vocab) if vocab is not None else None
        # Detector families used when a caller does not choose; spaCy only when it was loaded on purpose.
        self.default_use: frozenset[str] = ALL_DETECTORS if spacy is not None else DEFAULT_DETECTORS

    @property
    def detectors(self) -> list[str]:
        return [
            n for n, d in (("rules", self.rules), ("crf", self.crf), ("spacy", self.spacy)) if d is not None
        ]

    def candidates(self, text: str, strict: bool = False, use: frozenset[str] | None = None) -> list[Span]:
        """Raw candidates from every loaded detector in ``use`` (default: ``default_use``)."""
        use = self.default_use if use is None else use
        out: list[Span] = []
        if "rules" in use:
            out += self.rules.detect(text)
        if "crf" in use and self.crf is not None:
            out += (
                self.crf.detect_with_candidates(text, self.config.strict_floor)
                if strict
                else self.crf.detect(text)
            )
        if "spacy" in use and self.spacy is not None:
            out += self.spacy.detect(text)
        if strict and self.strict_rules is not None:
            out += self.strict_rules.detect(text)
        return out

    def detect(
        self,
        text: str,
        strict: bool = False,
        use: frozenset[str] | None = None,
        config: EnsembleConfig | None = None,
    ) -> list[Span]:
        spans = fuse(
            self.candidates(text, strict, use), config or self.config, strict, text if strict else None
        )
        if strict and self.vocab is not None:
            spans = expand_spans(text, spans, self.vocab)
        return spans

    def redact(
        self, text: str, mode: str = "surrogate", strict: bool = False, patient_key: str | None = None
    ) -> RedactionResult:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        spans = self.detect(text, strict)
        key = patient_key or self.surrogates.derive_patient_key(text, spans)
        redacted, replacements = self.surrogates.replace(text, spans, key, mode)
        return RedactionResult(redacted, spans, replacements, key, mode, strict)

    @classmethod
    def load(cls, model_dir: Path, secret: str, use_spacy: bool = False, day_first: bool = True) -> Redactor:
        """Build a Redactor from ``model_dir``; missing artefacts degrade to rules-only with a warning.

        spaCy is off by default: the benchmark shows it adds no accuracy and costs most of the throughput.
        """
        crf = None
        crf_path = model_dir / "crf.pkl"
        if crf_path.exists():
            crf = CRFDetector.load(crf_path)
        else:
            log.warning("no CRF model at %s; running rules-only", crf_path)
        config_path = model_dir / "ensemble.json"
        config = EnsembleConfig.load(config_path) if config_path.exists() else EnsembleConfig()
        vocab_path = model_dir / "vocab.json"
        vocab = SafeVocabulary.load(vocab_path) if vocab_path.exists() else None
        spacy = SpacyDetector() if use_spacy and spacy_available() else None
        return cls(RuleDetector(), crf, spacy, config, SurrogateEngine(secret, day_first=day_first), vocab)

    def info(self) -> dict[str, object]:
        return {
            "detectors": self.detectors,
            "crf": None
            if self.crf is None
            else {
                "n_notes": self.crf.info.n_notes,
                "n_tokens": self.crf.info.n_tokens,
                "train_seconds": self.crf.info.seconds,
            },
            "thresholds": {str(c): v for c, v in self.config.thresholds.items()},
            "strict_floor": self.config.strict_floor,
            "safe_vocabulary": None if self.vocab is None else len(self.vocab),
            "categories": [str(c) for c in Category],
        }


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))
