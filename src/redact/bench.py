"""Benchmark harness: ``uv run python -m redact.bench [--check]``.

Builds or loads the corpus, trains if the artefacts are missing, evaluates
every system on the held-out test split, measures throughput and surrogate
behaviour, and writes ``benchmarks/results.json`` plus ``benchmarks/RESULTS.md``.
``--check`` compares the results with ``benchmarks/thresholds.json`` and exits
non-zero on any breach, which is the CI quality gate.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from redact import __version__
from redact.corpus.dataset import DATA_DIR, build_or_load, corpus_stats
from redact.corpus.generator import DEFAULT_PATIENTS, DEFAULT_SEED, GeneratorConfig
from redact.dates import parse_date
from redact.metrics import evaluate
from redact.pipeline import ALL_DETECTORS, DEFAULT_DETECTORS, Redactor
from redact.schema import GOLD_CATEGORIES, HIPAA_IDENTIFIERS, Category, Note
from redact.train import MODEL_DIR, train_all, tune_for

BENCH_DIR = Path("benchmarks")
SYSTEMS: dict[str, frozenset[str]] = {
    "rules": frozenset({"rules"}),
    "crf": frozenset({"crf"}),
    "spacy": frozenset({"spacy"}),
    "ensemble": DEFAULT_DETECTORS,
    "ensemble+spacy": ALL_DETECTORS,
}


def ensure_artifacts(cfg: GeneratorConfig, model_dir: Path, data_dir: Path) -> None:
    if not (model_dir / "crf.pkl").exists() or not (model_dir / "ensemble.json").exists():
        train_all(cfg, model_dir, data_dir)


def evaluate_systems(redactor: Redactor, dev: list[Note], test: list[Note]) -> dict[str, object]:
    """Per-system metrics on the test split; single-detector systems get their own dev-tuned thresholds."""
    out: dict[str, object] = {}
    for name, use in SYSTEMS.items():
        if "spacy" in use and redactor.spacy is None:
            continue
        config = redactor.config if use == DEFAULT_DETECTORS else tune_for(redactor, dev, use)
        preds = [redactor.detect(n.text, strict=False, use=use, config=config) for n in test]
        result = evaluate(test, preds).to_dict()
        result["thresholds"] = {str(c): v for c, v in config.thresholds.items()}
        out[name] = result
    strict_preds = [redactor.detect(n.text, strict=True) for n in test]
    strict_result = evaluate(test, strict_preds).to_dict()
    strict_result["thresholds"] = {str(c): redactor.config.threshold(c, True) for c in Category}
    out["ensemble_strict"] = strict_result
    return out


def measure_throughput(redactor: Redactor, test: list[Note], runs: int) -> dict[str, object]:
    """Median wall-clock throughput over ``runs`` passes of the whole test split, single process."""
    chars = sum(len(n.text) for n in test)
    out: dict[str, object] = {"notes": len(test), "chars": chars, "runs": runs}
    stages = [
        ("rules_detect", lambda n: redactor.detect(n.text, use=frozenset({"rules"}))),
        ("crf_detect", lambda n: redactor.detect(n.text, use=frozenset({"crf"}))),
        ("ensemble_detect", lambda n: redactor.detect(n.text, use=DEFAULT_DETECTORS)),
        ("ensemble_redact_surrogate", lambda n: redactor.redact(n.text, "surrogate")),
        ("ensemble_strict_redact", lambda n: redactor.redact(n.text, "surrogate", strict=True)),
    ]
    if redactor.spacy is not None:
        stages.append(("ensemble_with_spacy_detect", lambda n: redactor.detect(n.text, use=ALL_DETECTORS)))
    for label, fn in stages:
        timings = []
        for _ in range(runs):
            started = time.perf_counter()
            for note in test:
                fn(note)
            timings.append(time.perf_counter() - started)
        seconds = statistics.median(timings)
        out[label] = {
            "seconds": round(seconds, 3),
            "notes_per_second": round(len(test) / seconds, 2),
            "chars_per_second": round(chars / seconds, 1),
        }
    return out


def measure_surrogates(redactor: Redactor, test: list[Note]) -> dict[str, object]:
    """Date shifting and consistency measured on gold spans, so detector errors do not blur it."""
    engine = redactor.surrogates
    by_patient: dict[str, list[Note]] = defaultdict(list)
    for note in test:
        by_patient[note.patient_id].append(note)
    dates_total = dates_shifted = intervals = intervals_ok = 0
    consistent = inconsistent = 0
    for pid, notes in by_patient.items():
        mapping: dict[tuple[str, str], set[str]] = defaultdict(set)
        for note in notes:
            _, reps = engine.replace(note.text, note.spans, patient_key=pid)
            parsed_pairs = []
            for rep in reps:
                original = note.text[rep.start : rep.end]
                mapping[(str(rep.category), original)].add(rep.surrogate)
                if rep.category is Category.DATE:
                    dates_total += 1
                    dates_shifted += 1 if rep.shifted else 0
                    before, after = (
                        parse_date(original, day_first=engine.day_first),
                        parse_date(rep.surrogate, day_first=engine.day_first),
                    )
                    if before and after and before.style not in {"d_mon", "month_d", "month_y", "mon_y"}:
                        parsed_pairs.append((before.value, after.value))
            for (b1, a1), (b2, a2) in zip(parsed_pairs, parsed_pairs[1:], strict=False):
                intervals += 1
                intervals_ok += 1 if (a2 - a1) == (b2 - b1) else 0
        for values in mapping.values():
            if len(values) == 1:
                consistent += 1
            else:
                inconsistent += 1
    return {
        "date_spans": dates_total,
        "dates_shifted": dates_shifted,
        "dates_masked_unparseable": dates_total - dates_shifted,
        "shift_success_rate": round(dates_shifted / dates_total, 6) if dates_total else 0.0,
        "interval_pairs": intervals,
        "intervals_preserved": intervals_ok,
        "interval_preservation_rate": round(intervals_ok / intervals, 6) if intervals else 0.0,
        "distinct_values": consistent + inconsistent,
        "consistent_values": consistent,
        "consistency_rate": round(consistent / (consistent + inconsistent), 6)
        if consistent + inconsistent
        else 0.0,
        "patients_with_multiple_notes": sum(1 for n in by_patient.values() if len(n) > 1),
    }


def run(
    cfg: GeneratorConfig,
    model_dir: Path = MODEL_DIR,
    data_dir: Path = DATA_DIR,
    runs: int = 3,
    use_spacy: bool = True,
) -> dict[str, object]:
    started = time.perf_counter()
    ensure_artifacts(cfg, model_dir, data_dir)
    corpus, corpus_file = build_or_load(cfg, data_dir)
    redactor = Redactor.load(model_dir, secret="benchmark-secret", use_spacy=use_spacy)
    train_info = (
        json.loads((model_dir / "train_info.json").read_text(encoding="utf-8"))
        if (model_dir / "train_info.json").exists()
        else {}
    )
    systems = evaluate_systems(redactor, corpus["dev"], corpus["test"])
    throughput = measure_throughput(redactor, corpus["test"], runs)
    surrogates = measure_surrogates(redactor, corpus["test"])
    return {
        "meta": {
            "redact_version": __version__,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "seed": cfg.seed,
            "n_patients": cfg.n_patients,
            "corpus_file": str(corpus_file),
            "corpus": corpus_stats(corpus),
            "detectors_default": sorted(DEFAULT_DETECTORS),
            "detectors_loaded": redactor.detectors,
            "crf": train_info.get("crf"),
            "safe_vocabulary_size": train_info.get("safe_vocabulary_size"),
            "bench_seconds": round(time.perf_counter() - started, 1),
            "command": "uv run python -m redact.bench",
        },
        "systems": systems,
        "throughput": throughput,
        "surrogates": surrogates,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _f(x: float) -> str:
    return f"{x:.4f}"


def render_markdown(results: dict[str, object]) -> str:
    """The tables that README.md embeds verbatim."""
    meta = results["meta"]  # type: ignore[index]
    systems = results["systems"]  # type: ignore[index]
    tp = results["throughput"]  # type: ignore[index]
    sg = results["surrogates"]  # type: ignore[index]
    test = meta["corpus"]["test"]  # type: ignore[index]
    lines = [
        f"Test split: {test['notes']} notes, {test['patients']} patients, {test['spans']} gold PHI spans, {test['chars']} characters. "
        f"Seed {meta['seed']}, {meta['n_patients']} patients in total. Measured on {meta['platform']} ({meta['machine']}), Python {meta['python']}, {meta['generated_at']}.",
        "",
        "| System | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked spans | Leaked notes | Over-redaction |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in systems.items():  # type: ignore[union-attr]
        s, rl, lk, ov = r["strict"]["micro"], r["relaxed"]["micro"], r["leakage"], r["over_redaction"]
        lines.append(
            f"| {name} | {_f(s['precision'])} | {_f(s['recall'])} | {_f(s['f1'])} | {_f(rl['f1'])} | {lk['leaked_spans']}/{lk['gold_spans']} ({_pct(lk['span_rate'])}) | {lk['leaked_notes']}/{lk['notes']} ({_pct(lk['note_rate'])}) | {_pct(ov['token_rate'])} |"
        )
    lines += [
        "",
        "Per category, ensemble (normal mode):",
        "",
        "| Category | HIPAA | Gold | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += _category_rows(systems["ensemble"])  # type: ignore[index]
    lines += [
        "",
        "Per category, ensemble strict mode:",
        "",
        "| Category | HIPAA | Gold | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += _category_rows(systems["ensemble_strict"])  # type: ignore[index]
    lines += [
        "",
        "Throughput (single process, median of {runs} runs over the test split, {chars} characters):".format(
            **tp
        ),
        "",
        "| Stage | Seconds | Notes/s | Chars/s |",
        "|---|---|---|---|",
    ]
    for key in (
        "rules_detect",
        "crf_detect",
        "ensemble_detect",
        "ensemble_redact_surrogate",
        "ensemble_strict_redact",
        "ensemble_with_spacy_detect",
    ):
        if key not in tp:
            continue
        t = tp[key]
        lines.append(f"| {key} | {t['seconds']} | {t['notes_per_second']} | {t['chars_per_second']} |")
    lines += [
        "",
        "Surrogates (gold spans, test split): "
        f"{sg['dates_shifted']}/{sg['date_spans']} dates shifted in their original format ({_pct(sg['shift_success_rate'])}), "
        f"{sg['dates_masked_unparseable']} masked as unparseable; intervals preserved {sg['intervals_preserved']}/{sg['interval_pairs']} ({_pct(sg['interval_preservation_rate'])}); "
        f"value-to-surrogate consistency {sg['consistent_values']}/{sg['distinct_values']} ({_pct(sg['consistency_rate'])}) across {sg['patients_with_multiple_notes']} patients with several notes.",
    ]
    return "\n".join(lines) + "\n"


def _category_rows(result: dict[str, object]) -> list[str]:
    rows = []
    strict, relaxed = result["strict"]["per_category"], result["relaxed"]["per_category"]  # type: ignore[index]
    for cat in list(GOLD_CATEGORIES) + [Category.OTHER_ID]:
        s = strict.get(str(cat))
        if s is None:
            continue
        r = relaxed.get(str(cat), {"f1": 0.0})
        gold = s["tp"] + s["fn"]
        hipaa = ",".join(str(i) for i in HIPAA_IDENTIFIERS[cat])
        leaked = result.get("leakage_by_category", {}).get(str(cat), 0)  # type: ignore[union-attr]
        rows.append(
            f"| {cat} | {hipaa} | {gold} | {_f(s['precision'])} | {_f(s['recall'])} | {_f(s['f1'])} | {_f(r['f1'])} | {leaked} |"
        )
    return rows


def sync_readme(markdown: str, readme: Path = Path("README.md")) -> bool:
    """Replace the block between the results markers in README.md; returns True if changed."""
    if not readme.exists():
        return False
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return False
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    updated = f"{head}{start}\n{markdown}{end}{tail}"
    if updated != text:
        readme.write_text(updated, encoding="utf-8")
        return True
    return False


def _lookup(results: dict[str, object], dotted: str) -> float:
    node: object = results
    for part in dotted.split("."):
        node = node[part]  # type: ignore[index]
    return float(node)  # type: ignore[arg-type]


def check(results: dict[str, object], gates_path: Path) -> list[str]:
    """Return a list of breached gates (empty means pass)."""
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    failures = []
    for dotted, rule in gates.items():
        value = _lookup(results, dotted)
        if "min" in rule and value < rule["min"]:
            failures.append(f"{dotted} = {value} < min {rule['min']}")
        if "max" in rule and value > rule["max"]:
            failures.append(f"{dotted} = {value} > max {rule['max']}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="run the de-identification benchmark")
    parser.add_argument("--n-patients", type=int, default=DEFAULT_PATIENTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--runs", type=int, default=3, help="timing repetitions for throughput")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--no-spacy", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="fail if benchmarks/thresholds.json gates are breached"
    )
    args = parser.parse_args(argv)
    results = run(
        GeneratorConfig(seed=args.seed, n_patients=args.n_patients),
        args.model_dir,
        args.data_dir,
        args.runs,
        not args.no_spacy,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    markdown = render_markdown(results)
    (args.out_dir / "RESULTS.md").write_text(markdown, encoding="utf-8")
    changed = sync_readme(markdown)
    print(markdown)
    print(
        f"wrote {args.out_dir / 'results.json'} and RESULTS.md; README {'updated' if changed else 'unchanged'}; bench took {results['meta']['bench_seconds']} s"
    )  # type: ignore[index]
    if args.check:
        failures = check(results, args.out_dir / "thresholds.json")
        for failure in failures:
            print(f"GATE FAILED: {failure}", file=sys.stderr)
        print("quality gate:", "FAIL" if failures else "PASS")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
