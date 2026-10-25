"""Shared fixtures: a small seeded corpus, a tiny CRF and a Redactor built from them."""

from __future__ import annotations

from pathlib import Path

import pytest

from redact.api.app import create_app
from redact.config import Settings
from redact.corpus.generator import GeneratorConfig, generate_corpus
from redact.detectors.crf import CRFDetector
from redact.detectors.rules import RuleDetector
from redact.ensemble import EnsembleConfig
from redact.lexicon import get_lexicon
from redact.pipeline import Redactor
from redact.schema import Note
from redact.strict import SafeVocabulary
from redact.surrogate import SurrogateEngine

SAMPLE_NOTE = """ADMISSION NOTE
Apollo Hospitals

Patient Name: Rajesh Kumar Sharma
MRN: MR482133907
DOB: 12/03/1932
Age/Sex: 92/M
Address: Flat 302, Shanti Apartments, Andheri West, Mumbai - 400058
Phone: +91 98765 43210   Email: rajesh.sharma@gmail.com
Aadhaar: 2363 0000 0000
Policy No.: ABHI/2019/96425268
Under the care of: Dr. Anita Desai, Reg. No. DMC/R/12345

Mr Sharma is a 92-year-old male from Pune who presented on 5 March 2024 with chest pain. He was seen by Dr. Desai. His daughter Priya (45 years) confirms the history. Murphy's sign negative. Glasgow Coma Scale 15. Henry Ford Hospital records from 2019 reviewed. BP 120/80, Temp 101 F. Started on Metformin 500 mg.
Pacemaker serial PM-4471-8821, UDI (01)00643169007222(21)SN8T4K2M. Vehicle MH 12 DE 1433 (VIN 1HGCM82633A004352). Joined from IP 103.21.58.7 via https://portal.apollo.in/p/4821339.
Follow up on 12 Mar 2024 with Dr. Anita Desai, Cardiology.
"""


@pytest.fixture(scope="session")
def lexicon():
    return get_lexicon()


@pytest.fixture(scope="session")
def small_corpus() -> dict[str, list[Note]]:
    return generate_corpus(GeneratorConfig(seed=7, n_patients=30))


@pytest.fixture(scope="session")
def tiny_crf(small_corpus) -> CRFDetector:
    return CRFDetector.train(small_corpus["train"], max_iterations=40)


@pytest.fixture(scope="session")
def vocab(small_corpus) -> SafeVocabulary:
    return SafeVocabulary.from_notes(small_corpus["train"])


@pytest.fixture(scope="session")
def rules() -> RuleDetector:
    return RuleDetector()


@pytest.fixture(scope="session")
def redactor(rules, tiny_crf, vocab) -> Redactor:
    return Redactor(rules, tiny_crf, None, EnsembleConfig(), SurrogateEngine("test-secret"), vocab)


@pytest.fixture(scope="session")
def rules_only_redactor(rules, vocab) -> Redactor:
    return Redactor(rules, None, None, EnsembleConfig(), SurrogateEngine("test-secret"), vocab)


@pytest.fixture
def sample_note() -> str:
    return SAMPLE_NOTE


@pytest.fixture
def app_factory(redactor, tmp_path: Path):
    def make(**overrides):
        settings = Settings(
            REDACT_AUDIT_LOG=tmp_path / "audit.jsonl",
            REDACT_BENCHMARK_RESULTS=tmp_path / "missing.json",
            **overrides,
        )
        return create_app(settings, redactor=redactor), settings

    return make


@pytest.fixture
def client(app_factory):
    from fastapi.testclient import TestClient

    app, _ = app_factory()
    with TestClient(app) as c:
        yield c
