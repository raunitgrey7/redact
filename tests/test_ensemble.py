"""Fusion, thresholds, overlap resolution and threshold tuning."""

from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from redact.ensemble import EnsembleConfig, fuse, fuse_cluster, resolve_overlaps, tune_thresholds
from redact.schema import Category, Note, Span


def test_noisy_or_across_detectors() -> None:
    cluster = [
        Span(0, 5, Category.NAME, 0.8, "rule:a"),
        Span(0, 5, Category.NAME, 0.9, "rule:b"),
        Span(0, 5, Category.NAME, 0.5, "crf"),
    ]
    fused = fuse_cluster(cluster)
    assert abs(fused.confidence - (1 - (1 - 0.9) * (1 - 0.5))) < 1e-9
    assert fused.source == "crf+rule"


def test_boundaries_follow_most_confident_or_union() -> None:
    cluster = [Span(0, 6, Category.NAME, 0.9, "rule:x"), Span(0, 12, Category.NAME, 0.4, "crf")]
    assert fuse_cluster(cluster).end == 6
    assert fuse_cluster(cluster, union=True).end == 12


def test_threshold_filters_and_strict_floor() -> None:
    cfg = EnsembleConfig()
    cfg.thresholds[Category.NAME] = 0.8
    cands = [Span(0, 5, Category.NAME, 0.6, "crf")]
    assert fuse(cands, cfg) == []
    assert len(fuse(cands, cfg, strict=True)) == 1


def test_normal_mode_drops_lower_confidence_overlap() -> None:
    spans = [Span(0, 10, Category.PHONE, 0.9, "rule"), Span(5, 15, Category.MRN, 0.7, "rule")]
    assert resolve_overlaps(spans, strict=False) == [spans[0]]


def test_strict_mode_merges_same_category_and_keeps_remainders() -> None:
    text = "Rajesh Kumar 12345 abc"
    same = [Span(0, 6, Category.NAME, 0.9, "crf"), Span(0, 12, Category.NAME, 0.3, "strict:unknown_word")]
    merged = resolve_overlaps(same, strict=True, text=text)
    assert merged == [Span(0, 12, Category.NAME, 0.9, "crf")]
    cross = [Span(13, 18, Category.MRN, 0.9, "rule"), Span(10, 22, Category.OTHER_ID, 0.3, "strict:digits")]
    out = resolve_overlaps(cross, strict=True, text=text)
    assert [text[s.start : s.end] for s in out] == ["ar", "12345", "abc"]


def test_config_round_trip(tmp_path: Path) -> None:
    cfg = EnsembleConfig(strict_floor=0.25)
    cfg.thresholds[Category.DATE] = 0.65
    cfg.save(tmp_path / "e.json")
    loaded = EnsembleConfig.load(tmp_path / "e.json")
    assert loaded.thresholds[Category.DATE] == 0.65 and loaded.strict_floor == 0.25
    assert loaded.threshold(Category.DATE, strict=True) == 0.25


def test_tune_thresholds_picks_grid_values_and_separates_noise() -> None:
    notes = [
        Note("n1", "p1", "x", "prose", "a" * 40, [Span(0, 5, Category.NAME), Span(10, 15, Category.DATE)])
    ]
    cands = [
        [
            Span(0, 5, Category.NAME, 0.9, "rule"),
            Span(10, 15, Category.DATE, 0.9, "rule"),
            Span(20, 25, Category.NAME, 0.45, "crf"),
            Span(30, 35, Category.DATE, 0.3, "crf"),
        ]
    ]
    cfg = tune_thresholds(notes, cands)
    assert cfg.thresholds[Category.NAME] > 0.45 and cfg.thresholds[Category.DATE] > 0.3
    assert all(round(v, 2) == v for v in cfg.thresholds.values())


span_strategy = st.builds(
    lambda a, b, c, conf, src: Span(min(a, b), max(a, b) + 1, c, conf, src),
    st.integers(0, 60),
    st.integers(0, 60),
    st.sampled_from(list(Category)),
    st.floats(0.0, 1.0),
    st.sampled_from(["rule:x", "crf", "spacy", "strict:digits"]),
)


@settings(max_examples=150)
@given(st.lists(span_strategy, max_size=12), st.booleans())
def test_fused_output_is_sorted_and_non_overlapping(cands, strict) -> None:
    text = "x" * 70
    out = fuse(cands, EnsembleConfig(), strict=strict, text=text if strict else None)
    for a, b in zip(out, out[1:], strict=False):
        assert a.end <= b.start
    assert all(0 <= s.start < s.end <= 70 for s in out)
