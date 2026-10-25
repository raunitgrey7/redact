"""Same seed, same output: corpus, detections and benchmark evaluation."""

import json

from redact.bench import evaluate_systems, measure_surrogates
from redact.corpus.generator import GeneratorConfig, generate_corpus
from redact.detectors.crf import CRFDetector


def test_detection_is_deterministic(redactor, sample_note: str) -> None:
    assert redactor.detect(sample_note) == redactor.detect(sample_note)
    assert redactor.redact(sample_note).text == redactor.redact(sample_note).text


def test_training_is_deterministic(small_corpus) -> None:
    notes = small_corpus["train"][:20]
    a = CRFDetector.train(notes, max_iterations=15)
    b = CRFDetector.train(notes, max_iterations=15)
    text = small_corpus["test"][0].text
    assert a.detect(text) == b.detect(text)


def test_evaluation_is_deterministic(redactor, small_corpus) -> None:
    dev, test = small_corpus["dev"][:10], small_corpus["test"][:10]
    first = json.dumps(evaluate_systems(redactor, dev, test), sort_keys=True)
    second = json.dumps(evaluate_systems(redactor, dev, test), sort_keys=True)
    assert first == second
    surrogates = measure_surrogates(redactor, test)
    assert surrogates == measure_surrogates(redactor, test) and surrogates["consistency_rate"] == 1.0


def test_generator_version_is_part_of_cache_key() -> None:
    from redact.corpus import dataset, generator

    key = dataset.config_key(GeneratorConfig(seed=1, n_patients=2))
    original = generator.GENERATOR_VERSION
    try:
        generator.GENERATOR_VERSION = original + "-x"
        dataset.GENERATOR_VERSION = generator.GENERATOR_VERSION
        assert dataset.config_key(GeneratorConfig(seed=1, n_patients=2)) != key
    finally:
        generator.GENERATOR_VERSION = original
        dataset.GENERATOR_VERSION = original
    assert generate_corpus(GeneratorConfig(seed=1, n_patients=2))["train"]
