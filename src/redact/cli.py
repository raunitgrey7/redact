"""Command line entry point: ``redact detect|redact|generate|train|bench|serve``."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from redact.config import Settings
from redact.corpus.generator import DEFAULT_SEED, GeneratorConfig, generate_patient_notes
from redact.lexicon import get_lexicon


def _read(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")


def _load_redactor(args: argparse.Namespace):  # noqa: ANN202
    from redact.pipeline import Redactor

    settings = Settings()
    return Redactor.load(
        args.model_dir or settings.model_dir,
        settings.secret,
        False if args.no_spacy else settings.use_spacy,
        settings.day_first,
    )


def cmd_detect(args: argparse.Namespace) -> int:
    text = _read(args.path)
    spans = _load_redactor(args).detect(text, strict=args.strict)
    for s in spans:
        print(json.dumps({**s.to_dict(), "text": text[s.start : s.end]}, ensure_ascii=False))
    return 0


def cmd_redact(args: argparse.Namespace) -> int:
    text = _read(args.path)
    result = _load_redactor(args).redact(
        text, mode=args.mode, strict=args.strict, patient_key=args.patient_key
    )
    if args.json:
        print(
            json.dumps(
                {
                    "text": result.text,
                    "patient_key": result.patient_key,
                    "counts": result.counts(),
                    "spans": [s.to_dict() for s in result.spans],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        sys.stdout.write(result.text)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    lex = get_lexicon()
    cfg = GeneratorConfig(seed=args.seed, n_patients=1)
    produced = 0
    index = 0
    while produced < args.n:
        for note in generate_patient_notes(rng, lex, cfg, args.split, index):
            if produced >= args.n:
                break
            if args.json:
                print(json.dumps(note.to_dict(), ensure_ascii=False))
            else:
                print(f"===== {note.note_id} [{note.fmt}] =====\n{note.text}")
            produced += 1
        index += 1
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("redact.api.app:app", host=args.host, port=args.port, reload=False, log_config=None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="redact", description="clinical text de-identification")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model-dir", type=Path, default=None)
        p.add_argument("--no-spacy", action="store_true")
        p.add_argument(
            "--strict", action="store_true", help="strict mode: maximal coverage, more over-redaction"
        )

    p = sub.add_parser("detect", help="print detected PHI spans as JSON lines")
    p.add_argument("path", help="file path or - for stdin")
    common(p)
    p.set_defaults(func=cmd_detect)
    p = sub.add_parser("redact", help="print the redacted text")
    p.add_argument("path")
    p.add_argument("--mode", choices=("surrogate", "mask", "hash"), default="surrogate")
    p.add_argument("--patient-key", default=None)
    p.add_argument("--json", action="store_true")
    common(p)
    p.set_defaults(func=cmd_redact)
    p = sub.add_parser("generate", help="print synthetic notes with gold spans")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--split", choices=("train", "dev", "test"), default="test")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_generate)
    p = sub.add_parser("train", help="train the CRF and tune thresholds (same as python -m redact.train)")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(func=lambda a: __import__("redact.train", fromlist=["main"]).main(a.args))
    p = sub.add_parser("bench", help="run the benchmark (same as python -m redact.bench)")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(func=lambda a: __import__("redact.bench", fromlist=["main"]).main(a.args))
    p = sub.add_parser("serve", help="start the API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
