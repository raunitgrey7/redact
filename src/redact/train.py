"""Train the CRF, build the safe vocabulary and tune the ensemble thresholds on the dev split.

Usage: ``uv run python -m redact.train [--n-patients N] [--seed S] [--iterations I] [--no-spacy]``.
Artefacts land in ``models/`` and are what the API and the benchmark load.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path

from redact import __version__
from redact.corpus.dataset import DATA_DIR, build_or_load, corpus_stats
from redact.corpus.generator import DEFAULT_PATIENTS, DEFAULT_SEED, GeneratorConfig
from redact.detectors.crf import CRFDetector
from redact.detectors.rules import RuleDetector
from redact.detectors.spacy_ner import available as spacy_available
from redact.ensemble import EnsembleConfig, tune_thresholds
from redact.pipeline import DEFAULT_DETECTORS, Redactor
from redact.schema import Note
from redact.strict import SafeVocabulary
from redact.surrogate import SurrogateEngine

MODEL_DIR = Path("models")
log = logging.getLogger("redact.train")


def train_all(
    cfg: GeneratorConfig, model_dir: Path = MODEL_DIR, data_dir: Path = DATA_DIR, iterations: int = 100
) -> dict[str, object]:
    """Build or load the corpus, train, tune and save. Returns the training record."""
    started = time.perf_counter()
    corpus, corpus_file = build_or_load(cfg, data_dir)
    crf = CRFDetector.train(corpus["train"], max_iterations=iterations)
    crf.save(model_dir / "crf.pkl")
    vocab = SafeVocabulary.from_notes(corpus["train"])
    vocab.save(model_dir / "vocab.json")
    redactor = Redactor(RuleDetector(), crf, None, EnsembleConfig(), SurrogateEngine("train"), vocab)
    tune_started = time.perf_counter()
    config = tune_for(redactor, corpus["dev"], DEFAULT_DETECTORS)
    config.save(model_dir / "ensemble.json")
    record: dict[str, object] = {
        "redact_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "corpus_file": str(corpus_file),
        "corpus": corpus_stats(corpus),
        "crf": {
            "n_notes": crf.info.n_notes,
            "n_tokens": crf.info.n_tokens,
            "train_seconds": crf.info.seconds,
            "max_iterations": iterations,
            "c1": crf.info.c1,
            "c2": crf.info.c2,
        },
        "safe_vocabulary_size": len(vocab),
        "spacy_available": spacy_available(),
        "thresholds": config.to_dict(),
        "tune_seconds": round(time.perf_counter() - tune_started, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
    }
    (model_dir / "train_info.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def tune_for(redactor: Redactor, dev: list[Note], use: frozenset[str]) -> EnsembleConfig:
    """Tune per-category thresholds for the detector subset ``use`` on the dev split."""
    candidates = [redactor.candidates(note.text, strict=False, use=use) for note in dev]
    return tune_thresholds(dev, candidates, redactor.config.strict_floor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="train the CRF and tune the ensemble")
    parser.add_argument("--n-patients", type=int, default=DEFAULT_PATIENTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    record = train_all(
        GeneratorConfig(seed=args.seed, n_patients=args.n_patients),
        args.model_dir,
        args.data_dir,
        args.iterations,
    )
    print(
        json.dumps(
            {
                k: record[k]
                for k in (
                    "crf",
                    "safe_vocabulary_size",
                    "spacy_available",
                    "thresholds",
                    "tune_seconds",
                    "total_seconds",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
