"""Generator guarantees: determinism, exact spans, held-out names, caching."""

import gzip
import hashlib
import json
import random
from pathlib import Path

import pytest

from redact.corpus.builder import NoteBuilder
from redact.corpus.dataset import build_or_load, corpus_stats, load_corpus, save_corpus
from redact.corpus.generator import FORMATS, NOTE_TYPES, GeneratorConfig, generate_corpus
from redact.corpus.noise import NoiseConfig, corrupt
from redact.lexicon import split_of
from redact.schema import GOLD_CATEGORIES, Category


def _digest(corpus) -> str:
    h = hashlib.sha256()
    for split in ("train", "dev", "test"):
        for note in corpus[split]:
            h.update(json.dumps(note.to_dict(), sort_keys=True).encode())
    return h.hexdigest()


def test_same_seed_same_corpus(small_corpus) -> None:
    again = generate_corpus(GeneratorConfig(seed=7, n_patients=30))
    assert _digest(again) == _digest(small_corpus)


def test_different_seed_different_corpus(small_corpus) -> None:
    other = generate_corpus(GeneratorConfig(seed=8, n_patients=30))
    assert _digest(other) != _digest(small_corpus)


def test_default_corpus_has_at_least_2000_notes() -> None:
    corpus = generate_corpus(GeneratorConfig())
    assert sum(len(v) for v in corpus.values()) >= 2000
    stats = corpus_stats(corpus)
    for split in ("train", "dev", "test"):
        assert set(stats[split]["by_category"]) == {str(c) for c in GOLD_CATEGORIES}
        assert set(stats[split]["by_format"]) == set(FORMATS)
        assert set(stats[split]["by_note_type"]) == set(NOTE_TYPES)


def test_spans_are_in_bounds_trimmed_and_non_overlapping(small_corpus) -> None:
    for notes in small_corpus.values():
        for note in notes:
            prev_end = -1
            for span in note.spans:
                assert 0 <= span.start < span.end <= len(note.text)
                fragment = note.text[span.start : span.end]
                assert fragment == fragment.strip()
                assert span.start >= prev_end
                prev_end = span.end
            assert "{" not in note.text and "}" not in note.text


def test_patients_do_not_cross_splits(small_corpus) -> None:
    ids = {split: {n.patient_id for n in notes} for split, notes in small_corpus.items()}
    assert (
        not (ids["train"] & ids["test"])
        and not (ids["train"] & ids["dev"])
        and not (ids["dev"] & ids["test"])
    )


def test_test_names_are_held_out_from_detector_dictionaries(small_corpus, lexicon) -> None:
    for note in small_corpus["test"]:
        if note.fmt == "ocr":
            continue
        for span in note.spans:
            if span.category is Category.NAME:
                for token in note.text[span.start : span.end].replace(",", " ").split():
                    if len(token) > 2 and token.isalpha():
                        assert split_of(token) == "test"
                        assert (
                            token.lower() not in lexicon.known_first
                            and token.lower() not in lexicon.known_last
                        )


def test_ages_over_89_are_labelled_and_younger_are_not(small_corpus) -> None:
    for notes in small_corpus.values():
        for note in notes:
            for span in note.spans:
                if span.category is Category.AGE:
                    assert int(note.text[span.start : span.end].strip()) > 89


def test_builder_tracks_spans_through_noise_and_wrapping() -> None:
    rng = random.Random(3)
    builder = NoteBuilder(rng, noise=NoiseConfig(char_rate=0.3, space_insert_rate=0.1, wrap_width=20))
    builder.fill(
        "Patient Name: {name}, lives at {addr} since forever and ever.\n",
        {
            "name": ("Rajesh Kumar Sharma", Category.NAME),
            "addr": ("14-B, Lajpat Nagar II, New Delhi 110024", Category.ADDRESS),
        },
    )
    text, spans = builder.build()
    assert len(spans) == 2
    for span in spans:
        fragment = text[span.start : span.end]
        assert fragment == fragment.strip() and len(fragment) >= 10


def test_corrupt_is_deterministic_for_a_seed() -> None:
    cfg = NoiseConfig(char_rate=0.2)
    assert corrupt("MRN 48213390 on 12/03/2024", random.Random(1), cfg) == corrupt(
        "MRN 48213390 on 12/03/2024", random.Random(1), cfg
    )


def test_save_load_round_trip_and_checksum(tmp_path: Path, small_corpus) -> None:
    path = tmp_path / "c.jsonl.gz"
    manifest = save_corpus(small_corpus, path)
    assert manifest["notes"]["train"] == len(small_corpus["train"])
    loaded = load_corpus(path)
    assert _digest(loaded) == _digest(small_corpus)
    with gzip.open(path, "at", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(ValueError):
        load_corpus(path)


def test_build_or_load_uses_cache(tmp_path: Path) -> None:
    cfg = GeneratorConfig(seed=11, n_patients=6)
    corpus, path = build_or_load(cfg, tmp_path)
    assert path.exists()
    corpus2, path2 = build_or_load(cfg, tmp_path)
    assert path2 == path and _digest(corpus2) == _digest(corpus)


def test_each_note_uses_one_numeric_date_convention(small_corpus) -> None:
    from redact.dates import parse_date
    from redact.surrogate import is_numeric_date

    checked = 0
    for notes in small_corpus.values():
        for note in notes:
            assert note.date_order in {"dmy", "mdy"}
            if note.fmt == "ocr":
                continue
            for span in note.spans:
                value = note.text[span.start : span.end]
                if span.category is Category.DATE and is_numeric_date(value):
                    assert parse_date(value, day_first=note.date_order == "dmy") is not None, (
                        note.note_id,
                        value,
                    )
                    checked += 1
    assert checked > 20
