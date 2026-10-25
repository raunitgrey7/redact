"""Tokenizer offsets and OCR-confusable normalisation."""

from hypothesis import given, settings
from hypothesis import strategies as st

from redact.text import line_starts, normalise_confusables, shape, tokenize


def test_tokenize_keeps_exact_offsets() -> None:
    text = "Dr. A. Desai +91 98765-43210\nMRN: MR482133907"
    for tok in tokenize(text):
        assert text[tok.start : tok.end] == tok.text


def test_tokenize_handles_unicode_letters() -> None:
    tokens = tokenize("राजेश Sharma 42")
    assert [t.text for t in tokens] == ["राजेश", "Sharma", "42"]


@settings(max_examples=200)
@given(st.text(min_size=0, max_size=200))
def test_tokenize_offsets_are_monotonic_and_cover_text(text: str) -> None:
    tokens = tokenize(text)
    last = 0
    for tok in tokens:
        assert tok.start >= last and tok.end > tok.start
        assert text[tok.start : tok.end] == tok.text
        last = tok.end
    rebuilt = "".join(t.text for t in tokens)
    assert rebuilt == "".join(ch for ch in text if not ch.isspace())


def test_normalise_confusables_is_length_preserving() -> None:
    text = "MRN l2O3-4S67 Blood lISt O2 sat 9S% on 12/O3/2O24 vitamin B12"
    out = normalise_confusables(text)
    assert len(out) == len(text)
    assert "1203-4567" in out and "12/03/2024" in out
    assert "Blood" in out and "lISt" in out and "O2" in out


def test_normalise_leaves_words_alone() -> None:
    text = "Dosage of Lasix was increased. O2 sats fine."
    assert normalise_confusables(text) == text


def test_shape_compression() -> None:
    assert shape("Rajesh") == "Xx"
    assert shape("MRN") == "X"
    assert shape("12/03") == "d/d"
    assert shape("Ab12-x") == "Xxd-x"


def test_line_starts() -> None:
    assert line_starts("a\nbc\n\nd") == {0, 2, 5, 6}
