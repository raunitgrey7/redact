"""Fusion of detector candidates into one non-overlapping set of PHI spans.

Candidates from different detectors that overlap with the same category are
treated as independent evidence and combined with a noisy-OR, which is what
"per-category confidence" means here. Per-category thresholds are tuned on
the dev split. Strict mode lowers every threshold to a floor, takes the union
of cluster boundaries instead of the most confident candidate's, and keeps the
non-overlapping remainder of a losing candidate instead of dropping it, so it
trades over-redaction for coverage.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from redact.schema import Category, Span, sort_spans

DEFAULT_THRESHOLD = 0.5
THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.2 + 0.05 * i, 2) for i in range(16))
_STRICT_SOURCE_PREFIX = "strict"


@dataclass(slots=True)
class EnsembleConfig:
    """Per-category acceptance thresholds and the strict-mode floor."""

    thresholds: dict[Category, float] = field(
        default_factory=lambda: dict.fromkeys(Category, DEFAULT_THRESHOLD)
    )
    strict_floor: float = 0.2

    def threshold(self, category: Category, strict: bool) -> float:
        base = self.thresholds.get(category, DEFAULT_THRESHOLD)
        return min(base, self.strict_floor) if strict else base

    def to_dict(self) -> dict[str, object]:
        return {
            "thresholds": {str(c): v for c, v in self.thresholds.items()},
            "strict_floor": self.strict_floor,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> EnsembleConfig:
        thresholds = {Category(k): float(v) for k, v in raw.get("thresholds", {}).items()}  # type: ignore[union-attr]
        for c in Category:
            thresholds.setdefault(c, DEFAULT_THRESHOLD)
        return cls(thresholds, float(raw.get("strict_floor", 0.2)))  # type: ignore[arg-type]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> EnsembleConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def detector_of(source: str) -> str:
    """Collapse rule names and CRF variants to their detector family."""
    return source.split(":", 1)[0]


def _clusters(candidates: list[Span]) -> list[list[Span]]:
    """Group transitively overlapping candidates of the same category."""
    out: list[list[Span]] = []
    for cat in {c.category for c in candidates}:
        current: list[Span] = []
        reach = -1
        for span in sorted((c for c in candidates if c.category == cat), key=lambda s: (s.start, s.end)):
            if current and span.start < reach:
                current.append(span)
                reach = max(reach, span.end)
            else:
                if current:
                    out.append(current)
                current, reach = [span], span.end
        if current:
            out.append(current)
    return out


def fuse_cluster(cluster: list[Span], union: bool = False) -> Span:
    """Noisy-OR across detector families; boundaries from the most confident candidate, or the union."""
    best_by_family: dict[str, float] = {}
    for span in cluster:
        family = detector_of(span.source)
        best_by_family[family] = max(best_by_family.get(family, 0.0), span.confidence)
    miss = 1.0
    for conf in best_by_family.values():
        miss *= 1.0 - conf
    fused = min(0.999, 1.0 - miss)
    anchor = max(cluster, key=lambda s: (s.confidence, s.end - s.start, -s.start))
    source = "+".join(sorted(best_by_family))
    if union:
        return Span(
            min(s.start for s in cluster), max(s.end for s in cluster), anchor.category, fused, source
        )
    return Span(anchor.start, anchor.end, anchor.category, fused, source)


def _remainders(span: Span, clash: list[Span], text: str | None) -> list[Span]:
    """Pieces of ``span`` not covered by ``clash``, trimmed to alphanumeric content."""
    pieces: list[Span] = []
    cursor = span.start
    for other in sorted(clash, key=lambda s: s.start):
        if other.start > cursor:
            pieces.append(Span(cursor, other.start, span.category, span.confidence, span.source))
        cursor = max(cursor, other.end)
    if cursor < span.end:
        pieces.append(Span(cursor, span.end, span.category, span.confidence, span.source))
    if text is None:
        return pieces
    trimmed: list[Span] = []
    for piece in pieces:
        m = re.search(r"[A-Za-z0-9].*[A-Za-z0-9]|[A-Za-z0-9]", text[piece.start : piece.end], re.S)
        if m:
            trimmed.append(
                Span(
                    piece.start + m.start(),
                    piece.start + m.end(),
                    piece.category,
                    piece.confidence,
                    piece.source,
                )
            )
    return trimmed


def resolve_overlaps(spans: list[Span], strict: bool, text: str | None = None) -> list[Span]:
    """Greedy acceptance by confidence.

    Normal mode drops a candidate that overlaps an accepted span. Strict mode
    merges same-category overlaps into one span and keeps the uncovered
    remainder of cross-category overlaps as separate spans.
    """
    accepted: list[Span] = []
    for span in sorted(spans, key=lambda s: (-s.confidence, s.start, -s.end)):
        clash = [a for a in accepted if a.overlaps(span)]
        if not clash:
            accepted.append(span)
            continue
        if not strict:
            continue
        same = [
            c
            for c in clash
            if c.category == span.category or (span.category is Category.NAME and c.category is Category.NAME)
        ]
        if same and len(same) == len(clash):
            for other in clash:
                accepted.remove(other)
            winner = max(clash, key=lambda s: s.confidence)
            accepted.append(
                Span(
                    min([span.start] + [c.start for c in clash]),
                    max([span.end] + [c.end for c in clash]),
                    winner.category,
                    winner.confidence,
                    winner.source,
                )
            )
            continue
        for piece in _remainders(span, clash, text):
            if not any(a.overlaps(piece) for a in accepted):
                accepted.append(piece)
    return sort_spans(accepted)


def fuse(
    candidates: list[Span], config: EnsembleConfig, strict: bool = False, text: str | None = None
) -> list[Span]:
    """Cluster, combine, threshold and resolve overlaps."""
    fused = [fuse_cluster(cluster, union=strict) for cluster in _clusters(candidates)]
    kept = [s for s in fused if s.confidence >= config.threshold(s.category, strict)]
    return resolve_overlaps(kept, strict, text)


def _strict_counts(gold: list[set[tuple[int, int, Category]]], preds: list[list[Span]]) -> float:
    """Micro strict F1 from pre-built gold key sets; the hot loop of threshold tuning."""
    tp = fp = fn = 0
    for keys, spans in zip(gold, preds, strict=True):
        pred_keys = {(s.start, s.end, s.category) for s in spans}
        hit = len(keys & pred_keys)
        tp += hit
        fp += len(pred_keys) - hit
        fn += len(keys) - hit
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def tune_thresholds(notes: list, candidates: list[list[Span]], strict_floor: float = 0.2) -> EnsembleConfig:
    """Coordinate ascent over per-category thresholds maximising strict micro-F1 on ``notes``.

    One pass over the categories in a fixed order, each evaluated on the whole
    grid with the other thresholds held fixed. Deterministic, and fast because
    clustering happens once and only the threshold step is repeated.
    """
    config = EnsembleConfig(strict_floor=strict_floor)
    fused_all = [[fuse_cluster(c) for c in _clusters(cands)] for cands in candidates]
    gold = [{(s.start, s.end, s.category) for s in note.spans} for note in notes]

    def score(cfg: EnsembleConfig) -> float:
        preds = [
            resolve_overlaps([s for s in fused if s.confidence >= cfg.threshold(s.category, False)], False)
            for fused in fused_all
        ]
        return _strict_counts(gold, preds)

    best = score(config)
    for category in Category:
        best_value = config.thresholds[category]
        for value in THRESHOLD_GRID:
            config.thresholds[category] = value
            current = score(config)
            if current > best + 1e-9:
                best, best_value = current, value
        config.thresholds[category] = best_value
    return config
