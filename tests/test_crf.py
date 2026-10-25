"""CRF features, BIO projection and training on the small corpus."""

from pathlib import Path

from redact.detectors.crf import (
    CRFDetector,
    bio_labels,
    candidates_from_marginals,
    spans_from_labels,
    token_features,
)
from redact.schema import Category, Span
from redact.text import Token, tokenize


def test_bio_round_trip_on_gold(small_corpus) -> None:
    for note in small_corpus["train"][:50]:
        tokens = tokenize(note.text)
        back = spans_from_labels(tokens, bio_labels(tokens, note.spans), None, "gold")
        assert {(s.start, s.end, s.category) for s in back} == {
            (s.start, s.end, s.category) for s in note.spans
        }


def test_adjacent_spans_get_separate_b_tags() -> None:
    text = "Sharma Verma"
    tokens = tokenize(text)
    spans = [Span(0, 6, Category.NAME), Span(7, 12, Category.NAME)]
    assert bio_labels(tokens, spans) == ["B-NAME", "B-NAME"]


def test_candidates_from_marginals_groups_runs() -> None:
    tokens = [Token("a", 0, 1), Token("b", 2, 3), Token("c", 4, 5)]
    marginals = [{"O": 0.3, "B-NAME": 0.7}, {"O": 0.4, "I-NAME": 0.6}, {"O": 0.95, "B-DATE": 0.05}]
    cands = candidates_from_marginals(tokens, marginals, 0.5, "crf:marginal")
    assert (
        len(cands) == 1 and cands[0].start == 0 and cands[0].end == 3 and cands[0].category is Category.NAME
    )


def test_anonymised_features_drop_identity(lexicon) -> None:
    text = "Patient Rajesh Sharma admitted"
    tokens = tokenize(text)
    plain = token_features(tokens, text, lexicon)
    hidden = token_features(tokens, text, lexicon, anonymise={1, 2})
    assert plain[1]["w"] == "rajesh" and hidden[1]["w"] == "<unk>"
    assert "first" in plain[1] and "first" not in hidden[1]
    assert hidden[0]["1:w"] == "<unk>"


def test_tiny_crf_learns_structured_categories(tiny_crf, small_corpus) -> None:
    hits = total = 0
    for note in small_corpus["test"]:
        preds = {(s.start, s.end, s.category) for s in tiny_crf.detect(note.text)}
        for g in note.spans:
            if g.category in {Category.DATE, Category.PHONE, Category.EMAIL}:
                total += 1
                hits += (g.start, g.end, g.category) in preds
    assert total > 50 and hits / total > 0.6


def test_confidence_is_a_probability(tiny_crf, sample_note: str) -> None:
    spans = tiny_crf.detect(sample_note)
    assert spans and all(0.0 < s.confidence <= 1.0 and s.source == "crf" for s in spans)


def test_save_and_load_give_identical_predictions(tiny_crf, tmp_path: Path, sample_note: str) -> None:
    path = tmp_path / "crf.pkl"
    tiny_crf.save(path)
    loaded = CRFDetector.load(path)
    assert loaded.detect(sample_note) == tiny_crf.detect(sample_note)
    assert loaded.info.n_notes == tiny_crf.info.n_notes
