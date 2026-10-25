"""Strict mode: catch-alls, expansion and the coverage superset property."""

from pathlib import Path

from redact.schema import Category, Span
from redact.strict import SafeVocabulary, StrictRules, expand_spans


def _texts(text, spans):
    return [text[s.start : s.end] for s in spans]


def test_digit_runs_and_codes_are_flagged(vocab) -> None:
    text = "TLC 12000, serial PZK612345S, plate DL13Y2471, a 92-year-old, Hb 12.5"
    out = StrictRules(vocab).detect(text)
    flagged = _texts(text, out)
    assert "12000" in flagged and "PZK612345S" in flagged and "DL13Y2471" in flagged
    assert "92-year-old" not in flagged and "12.5" not in flagged


def test_unknown_capitalised_runs_become_name_candidates() -> None:
    vocab = SafeVocabulary(
        ["the", "patient", "was", "seen", "by", "on", "arrival", "her", "sister", "confirms"]
    )
    text = "The patient was seen by Kcsh ov Mishra on arrival. Her sister Rakesh D'Souza confirms."
    out = [s for s in StrictRules(vocab).detect(text) if s.category is Category.NAME]
    assert _texts(text, out) == ["Kcsh ov Mishra", "Rakesh D'Souza"]


def test_month_fragments_and_contacts() -> None:
    vocab = SafeVocabulary([])
    text = "on lst September 2023 mail y.ogesh@hotmail.com"
    out = StrictRules(vocab).detect(text)
    assert "September 2023" in _texts(text, out) and "y.ogesh@hotmail.com" in _texts(text, out)


def test_expand_spans_absorbs_fragments() -> None:
    vocab = SafeVocabulary(["seen", "by", "on", "dr", "the"])
    text = "Seen by Dr. Kcsh ov Mishra on lst September 2023 at 2024-01-3 l."
    spans = [
        Span(text.index("Mishra"), text.index("Mishra") + 6, Category.NAME, 0.9, "crf"),
        Span(text.index("September"), text.index("2023") + 4, Category.DATE, 0.9, "rule"),
        Span(text.index("2024-01-3"), text.index("2024-01-3") + 9, Category.DATE, 0.9, "crf"),
    ]
    grown = _texts(text, expand_spans(text, spans, vocab))
    assert grown == ["Kcsh ov Mishra", "lst September 2023", "2024-01-3 l"]


def test_expansion_stops_at_labels_and_stop_words() -> None:
    vocab = SafeVocabulary(["patient", "name"])
    text = "Patient Name: Rajesh Sharma\nMRN: 1"
    spans = [Span(text.index("Rajesh"), text.index("Sharma") + 6, Category.NAME, 0.9, "rule")]
    assert _texts(text, expand_spans(text, spans, vocab)) == ["Rajesh Sharma"]


def test_strict_covers_everything_normal_covers(redactor, small_corpus) -> None:
    for note in small_corpus["test"][:25]:
        normal = redactor.detect(note.text)
        strict = redactor.detect(note.text, strict=True)
        for s in normal:
            covered = sum(max(0, min(s.end, t.end) - max(s.start, t.start)) for t in strict if t.overlaps(s))
            assert covered == len(s), (note.note_id, note.text[s.start : s.end])


def test_strict_reduces_leakage_on_small_corpus(redactor, small_corpus) -> None:
    def leaked(strict: bool) -> int:
        count = 0
        for note in small_corpus["test"]:
            preds = redactor.detect(note.text, strict=strict)
            for g in note.spans:
                covered = sum(
                    max(0, min(g.end, p.end) - max(g.start, p.start)) for p in preds if p.overlaps(g)
                )
                count += covered < len(g)
        return count

    assert leaked(True) < leaked(False)


def test_vocabulary_round_trip(tmp_path: Path, vocab) -> None:
    vocab.save(tmp_path / "v.json")
    loaded = SafeVocabulary.load(tmp_path / "v.json")
    assert len(loaded) == len(vocab) and "patient" in loaded and "Patient" in loaded


def test_snap_and_fragment_growth_cover_ocr_damage() -> None:
    vocab = SafeVocabulary(["her", "father", "confirms", "reg", "no", "facility", "mrs", "years", "old"])
    text = "Her fother, 5enthil Rastogi confirms. Reg. No R mC/R/44491\nFacility"
    spans = [
        Span(text.index("enthil"), text.index("Rastogi") + 7, Category.NAME, 0.3, "strict:unknown_word"),
        Span(text.index("R/44491"), text.index("R/44491") + 7, Category.OTHER_ID, 0.3, "strict:code"),
    ]
    assert _texts(text, expand_spans(text, spans, vocab)) == ["5enthil Rastogi", "R mC/R/44491"]


def test_initial_plus_unknown_fragment_is_a_name_candidate() -> None:
    vocab = SafeVocabulary(["mrs", "years", "old", "was", "brought"])
    text = "Mrs K odam, 35 years old, was brought in"
    names = [text[s.start : s.end] for s in StrictRules(vocab).detect(text) if s.category is Category.NAME]
    assert "K odam" in names
