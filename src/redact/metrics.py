"""Span-level evaluation: strict and relaxed P/R/F1 per category, leakage and over-redaction.

Definitions (see docs/EVALUATION.md):
- strict: a prediction is correct only if start, end and category all match a gold span;
- relaxed: a gold span counts as found if any prediction of the same category overlaps it;
- leakage: a gold span leaks if any of its non-whitespace characters is not covered by a prediction of
  any category (whitespace carries no PHI, and a surrogate keeps the original spacing);
- over-redaction: non-PHI tokens that fall inside a predicted span, as a fraction of all non-PHI tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from redact.schema import GOLD_CATEGORIES, Category, Note, Span
from redact.text import tokenize


@dataclass(slots=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass(slots=True)
class Evaluation:
    """Accumulated metrics over a set of notes."""

    strict: dict[Category, Counts] = field(default_factory=lambda: {c: Counts() for c in Category})
    relaxed: dict[Category, Counts] = field(default_factory=lambda: {c: Counts() for c in Category})
    gold_spans: int = 0
    leaked_spans: int = 0
    gold_chars: int = 0
    leaked_chars: int = 0
    notes: int = 0
    leaked_notes: int = 0
    non_phi_tokens: int = 0
    over_redacted_tokens: int = 0
    category_confusions: int = 0
    leaked_by_category: dict[Category, int] = field(default_factory=lambda: dict.fromkeys(Category, 0))

    def to_dict(self) -> dict[str, object]:
        strict_micro, relaxed_micro = Counts(), Counts()
        for c in GOLD_CATEGORIES:
            strict_micro.add(self.strict[c])
            relaxed_micro.add(self.relaxed[c])
        strict_micro.fp += self.strict[Category.OTHER_ID].fp
        relaxed_micro.fp += self.relaxed[Category.OTHER_ID].fp
        present = [c for c in GOLD_CATEGORIES if self.strict[c].tp + self.strict[c].fn > 0]
        return {
            "strict": {
                "micro": strict_micro.to_dict(),
                "macro_f1": round(sum(self.strict[c].f1 for c in present) / len(present), 4)
                if present
                else 0.0,
                "per_category": {
                    str(c): self.strict[c].to_dict()
                    for c in Category
                    if self.strict[c].tp + self.strict[c].fp + self.strict[c].fn
                },
            },
            "relaxed": {
                "micro": relaxed_micro.to_dict(),
                "macro_f1": round(sum(self.relaxed[c].f1 for c in present) / len(present), 4)
                if present
                else 0.0,
                "per_category": {
                    str(c): self.relaxed[c].to_dict()
                    for c in Category
                    if self.relaxed[c].tp + self.relaxed[c].fp + self.relaxed[c].fn
                },
            },
            "leakage": {
                "gold_spans": self.gold_spans,
                "leaked_spans": self.leaked_spans,
                "span_rate": round(self.leaked_spans / self.gold_spans, 6) if self.gold_spans else 0.0,
                "char_rate": round(self.leaked_chars / self.gold_chars, 6) if self.gold_chars else 0.0,
                "notes": self.notes,
                "leaked_notes": self.leaked_notes,
                "note_rate": round(self.leaked_notes / self.notes, 6) if self.notes else 0.0,
            },
            "over_redaction": {
                "non_phi_tokens": self.non_phi_tokens,
                "over_redacted_tokens": self.over_redacted_tokens,
                "token_rate": round(self.over_redacted_tokens / self.non_phi_tokens, 6)
                if self.non_phi_tokens
                else 0.0,
            },
            "category_confusions": self.category_confusions,
            "leakage_by_category": {
                str(c): n for c, n in self.leaked_by_category.items() if self.strict[c].tp + self.strict[c].fn
            },
        }


def _uncovered(span: Span, preds: list[Span], text: str) -> tuple[int, int]:
    """(uncovered, total) non-whitespace characters of ``span`` given the predictions."""
    covered = [False] * len(span)
    for p in preds:
        if p.end <= span.start or p.start >= span.end:
            continue
        for i in range(max(p.start, span.start) - span.start, min(p.end, span.end) - span.start):
            covered[i] = True
    total = missing = 0
    for i, flag in enumerate(covered):
        if not text[span.start + i].isspace():
            total += 1
            missing += 0 if flag else 1
    return missing, total


def evaluate_note(note: Note, preds: list[Span], ev: Evaluation) -> None:
    """Accumulate one note's metrics into ``ev``."""
    gold = note.spans
    gold_keys = {(g.start, g.end, g.category) for g in gold}
    pred_keys = {(p.start, p.end, p.category) for p in preds}
    for g in gold:
        ev.strict[g.category].tp += 1 if (g.start, g.end, g.category) in pred_keys else 0
        ev.strict[g.category].fn += 0 if (g.start, g.end, g.category) in pred_keys else 1
        same_cat = [p for p in preds if p.category == g.category and p.overlaps(g)]
        if same_cat:
            ev.relaxed[g.category].tp += 1
        else:
            ev.relaxed[g.category].fn += 1
            if _uncovered(g, preds, note.text)[0] == 0:
                ev.category_confusions += 1
    for p in preds:
        if (p.start, p.end, p.category) not in gold_keys:
            ev.strict[p.category].fp += 1
        if not any(g.category == p.category and g.overlaps(p) for g in gold):
            ev.relaxed[p.category].fp += 1
    leaked_here = 0
    for g in gold:
        missing, total = _uncovered(g, preds, note.text)
        ev.gold_chars += total
        ev.leaked_chars += missing
        if missing:
            leaked_here += 1
            ev.leaked_by_category[g.category] += 1
    ev.gold_spans += len(gold)
    ev.leaked_spans += leaked_here
    ev.notes += 1
    ev.leaked_notes += 1 if leaked_here else 0
    for tok in tokenize(note.text):
        in_gold = any(g.start <= tok.start and tok.end <= g.end for g in gold)
        if in_gold:
            continue
        ev.non_phi_tokens += 1
        if any(p.start < tok.end and tok.start < p.end for p in preds):
            ev.over_redacted_tokens += 1


def evaluate(notes: list[Note], predictions: list[list[Span]]) -> Evaluation:
    ev = Evaluation()
    for note, preds in zip(notes, predictions, strict=True):
        evaluate_note(note, preds, ev)
    return ev
