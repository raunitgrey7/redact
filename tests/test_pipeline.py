"""The Redactor end to end."""

import logging
from pathlib import Path

import pytest

from redact.pipeline import MODES, Redactor
from redact.schema import Category


def test_detect_returns_sorted_non_overlapping_spans(redactor, sample_note: str) -> None:
    spans = redactor.detect(sample_note)
    assert spans
    for a, b in zip(spans, spans[1:], strict=False):
        assert a.end <= b.start
    categories = {s.category for s in spans}
    assert {
        Category.NAME,
        Category.MRN,
        Category.DATE,
        Category.PHONE,
        Category.EMAIL,
        Category.ADDRESS,
        Category.AGE,
    } <= categories


@pytest.mark.parametrize("mode", MODES)
def test_redact_modes_remove_phi(redactor, sample_note: str, mode: str) -> None:
    result = redactor.redact(sample_note, mode=mode)
    assert (
        "Rajesh" not in result.text
        and "98765 43210" not in result.text
        and "rajesh.sharma@gmail.com" not in result.text
    )
    assert result.mode == mode and result.counts()["NAME"] >= 3
    if mode == "mask":
        assert "[NAME]" in result.text and "[DATE]" in result.text


def test_patient_key_defaults_to_mrn(redactor, sample_note: str) -> None:
    result = redactor.redact(sample_note)
    assert result.patient_key == "MR482133907"
    assert redactor.redact(sample_note, patient_key="other").patient_key == "other"


def test_consistent_surrogates_across_two_notes_of_one_patient(redactor) -> None:
    a = redactor.redact("Patient Name: Kamla Parikh\nMRN: 48213390\nDOB: 12/03/1932\n", patient_key="K1")
    b = redactor.redact("Patient: Kamla Parikh\nDischarged on 15/03/1932. MRN 48213390.", patient_key="K1")
    name_a = a.text.splitlines()[0].split(": ")[1]
    assert name_a in b.text
    assert "12/03/1932" not in a.text and "15/03/1932" not in b.text


def test_unknown_mode_rejected(redactor) -> None:
    with pytest.raises(ValueError):
        redactor.redact("x", mode="nonsense")


def test_load_degrades_to_rules_only(tmp_path: Path, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        red = Redactor.load(tmp_path, secret="s")
    assert red.crf is None and red.detectors == ["rules"]
    assert any("rules-only" in r.message for r in caplog.records)
    assert red.detect("Phone: +91 98765 43210")


def test_info_lists_thresholds(redactor) -> None:
    info = redactor.info()
    assert set(info["thresholds"]) == {str(c) for c in Category} and "crf" in info["detectors"]


def test_default_detectors_exclude_spacy_unless_loaded(redactor) -> None:
    from redact.pipeline import DEFAULT_DETECTORS

    assert redactor.spacy is None and redactor.default_use == DEFAULT_DETECTORS
