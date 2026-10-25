"""Metric definitions on hand-built examples."""

from redact.metrics import Counts, evaluate
from redact.schema import Category, Note, Span


def _note(text: str, spans: list[Span]) -> Note:
    return Note("n", "p", "t", "prose", text, spans)


def test_counts_math() -> None:
    c = Counts(tp=3, fp=1, fn=1)
    assert c.precision == 0.75 and c.recall == 0.75 and c.f1 == 0.75
    assert Counts().f1 == 0.0


def test_strict_vs_relaxed() -> None:
    text = "Rajesh Sharma visited on 12/03/2024"
    gold = [Span(0, 13, Category.NAME), Span(25, 35, Category.DATE)]
    preds = [Span(0, 6, Category.NAME, 0.9, "crf"), Span(25, 35, Category.DATE, 0.9, "rule")]
    ev = evaluate([_note(text, gold)], [preds]).to_dict()
    assert (
        ev["strict"]["micro"]["tp"] == 1
        and ev["strict"]["micro"]["fp"] == 1
        and ev["strict"]["micro"]["fn"] == 1
    )
    assert ev["relaxed"]["micro"]["tp"] == 2 and ev["relaxed"]["micro"]["fp"] == 0


def test_leakage_counts_uncovered_characters() -> None:
    text = "Rajesh Sharma visited"
    gold = [Span(0, 13, Category.NAME)]
    ev = evaluate([_note(text, gold)], [[Span(0, 6, Category.NAME, 1.0, "x")]]).to_dict()
    assert ev["leakage"]["leaked_spans"] == 1 and ev["leakage"]["leaked_notes"] == 1
    assert abs(ev["leakage"]["char_rate"] - 6 / 12) < 1e-6
    assert ev["leakage_by_category"]["NAME"] == 1


def test_category_confusion_is_not_leakage() -> None:
    text = "MRN 48213390"
    gold = [Span(4, 12, Category.MRN)]
    ev = evaluate([_note(text, gold)], [[Span(4, 12, Category.PHONE, 1.0, "x")]]).to_dict()
    assert ev["leakage"]["leaked_spans"] == 0 and ev["category_confusions"] == 1
    assert ev["strict"]["micro"]["fp"] == 1 and ev["strict"]["micro"]["fn"] == 1


def test_over_redaction_counts_non_phi_tokens() -> None:
    text = "Rajesh Sharma visited the clinic today"
    gold = [Span(0, 13, Category.NAME)]
    ev = evaluate([_note(text, gold)], [[Span(0, 21, Category.NAME, 1.0, "x")]]).to_dict()
    assert ev["over_redaction"]["non_phi_tokens"] == 4 and ev["over_redaction"]["over_redacted_tokens"] == 1


def test_other_id_false_positives_count_against_precision() -> None:
    text = "value 12345"
    ev = evaluate([_note(text, [])], [[Span(6, 11, Category.OTHER_ID, 0.3, "strict:digits")]]).to_dict()
    assert ev["strict"]["micro"]["fp"] == 1 and ev["strict"]["micro"]["precision"] == 0.0


def test_empty_predictions() -> None:
    ev = evaluate([_note("abc", [])], [[]]).to_dict()
    assert ev["strict"]["micro"]["f1"] == 0.0 and ev["leakage"]["span_rate"] == 0.0


def test_whitespace_inside_a_span_is_not_leakage() -> None:
    text = "Phone 67548 70133 today"
    gold = [Span(6, 17, Category.PHONE)]
    preds = [Span(6, 11, Category.PHONE, 0.9, "x"), Span(12, 17, Category.PHONE, 0.9, "x")]
    ev = evaluate([_note(text, gold)], [preds]).to_dict()
    assert ev["leakage"]["leaked_spans"] == 0 and ev["leakage"]["char_rate"] == 0.0
