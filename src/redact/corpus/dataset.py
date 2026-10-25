"""Corpus caching under ``data/`` with a manifest that pins the generator configuration.

The corpus is cheap to regenerate, but caching it with a checksum keeps every
benchmark run on byte-identical data and makes a stale cache (different seed,
size or generator version) impossible to use by accident.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from redact.corpus.generator import GENERATOR_VERSION, GeneratorConfig, generate_corpus
from redact.schema import Note

DATA_DIR = Path("data")


def config_key(cfg: GeneratorConfig) -> str:
    payload = json.dumps({"version": GENERATOR_VERSION, **asdict(cfg)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def corpus_path(cfg: GeneratorConfig, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"corpus_{cfg.seed}_{cfg.n_patients}_{config_key(cfg)}.jsonl.gz"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_corpus(corpus: dict[str, list[Note]], path: Path) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as fh:
        for split, notes in corpus.items():
            for note in notes:
                fh.write(json.dumps({"split": split, **note.to_dict()}, ensure_ascii=False) + "\n")
    manifest = {
        "file": path.name,
        "sha256": _sha256(path),
        "generator_version": GENERATOR_VERSION,
        "notes": {split: len(notes) for split, notes in corpus.items()},
        "spans": {split: sum(len(n.spans) for n in notes) for split, notes in corpus.items()},
    }
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_corpus(path: Path) -> dict[str, list[Note]]:
    manifest_path = path.with_suffix(".manifest.json")
    if manifest_path.exists():
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))["sha256"]
        if _sha256(path) != expected:
            raise ValueError(f"checksum mismatch for {path}; delete it and regenerate")
    out: dict[str, list[Note]] = {"train": [], "dev": [], "test": []}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            raw = json.loads(line)
            out[raw.pop("split")].append(Note.from_dict(raw))
    return out


def build_or_load(cfg: GeneratorConfig, data_dir: Path = DATA_DIR) -> tuple[dict[str, list[Note]], Path]:
    """Return the cached corpus for ``cfg``, generating and caching it when absent or corrupt."""
    path = corpus_path(cfg, data_dir)
    if path.exists():
        try:
            return load_corpus(path), path
        except ValueError:
            path.unlink()
    corpus = generate_corpus(cfg)
    save_corpus(corpus, path)
    return corpus, path


def corpus_stats(corpus: dict[str, list[Note]]) -> dict[str, object]:
    """Counts used in the benchmark metadata and the evaluation docs."""
    stats: dict[str, object] = {}
    for split, notes in corpus.items():
        by_cat: dict[str, int] = {}
        by_fmt: dict[str, int] = {}
        by_type: dict[str, int] = {}
        for note in notes:
            by_fmt[note.fmt] = by_fmt.get(note.fmt, 0) + 1
            by_type[note.note_type] = by_type.get(note.note_type, 0) + 1
            for span in note.spans:
                by_cat[str(span.category)] = by_cat.get(str(span.category), 0) + 1
        stats[split] = {
            "notes": len(notes),
            "patients": len({n.patient_id for n in notes}),
            "chars": sum(len(n.text) for n in notes),
            "spans": sum(len(n.spans) for n in notes),
            "by_category": dict(sorted(by_cat.items())),
            "by_format": dict(sorted(by_fmt.items())),
            "by_note_type": dict(sorted(by_type.items())),
        }
    return stats
