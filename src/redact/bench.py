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
from redact.corpus.generator import DEFAULT_PATIENTS, DEFAULT_SEED, GeneratorConfig, generate_corpus
from redact.dates import PARTIAL_STYLES, parse_date
from redact.lexicon import get_lexicon
from redact.metrics import evaluate
from redact.pipeline import ALL_DETECTORS, DEFAULT_DETECTORS, Redactor
from redact.schema import GOLD_CATEGORIES, HIPAA_IDENTIFIERS, Category, Note
from redact.surrogate import SurrogateEngine, is_numeric_date
from redact.text import normalise_confusables
from redact.train import MODEL_DIR, train_all, tune_for

BENCH_DIR = Path("benchmarks")
# A corpus seed used only for the final measurement: the main test split was inspected during error
# analysis, this one never was, so it is the uncontaminated estimate for unseen notes.
FRESH_SEED = 20261025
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
    strict_preds = [redactor.detect(n.text, strict=True, use=DEFAULT_DETECTORS) for n in test]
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
    """Date shifting and consistency on gold spans, so detector errors do not blur them.

    Original dates and their surrogates are both read in the note's true numeric convention (gold
    metadata), so an interval counts as preserved only if a reader of that note would see it intact.
    """
    engine = redactor.surrogates
    by_patient: dict[str, list[Note]] = defaultdict(list)
    for note in test:
        by_patient[note.patient_id].append(note)
    counts: dict[str, int] = defaultdict(int)
    for pid, notes in by_patient.items():
        mapping: dict[tuple[str, str], set[str]] = defaultdict(set)
        for note in notes:
            _measure_note(engine, note, pid, mapping, counts)
        for values in mapping.values():
            counts["consistent" if len(values) == 1 else "inconsistent"] += 1
    distinct = counts["consistent"] + counts["inconsistent"]
    return {
        "date_spans": counts["dates"],
        "dates_shifted": counts["shifted"],
        "dates_masked_unparseable": counts["dates"] - counts["shifted"],
        "shift_success_rate": _rate(counts["shifted"], counts["dates"]),
        "interval_pairs": counts["intervals"],
        "intervals_preserved": counts["intervals_ok"],
        "interval_preservation_rate": _rate(counts["intervals_ok"], counts["intervals"]),
        "notes_with_numeric_dates": counts["order_notes"],
        "date_order_inferred_correctly": counts["order_ok"],
        "date_order_accuracy": _rate(counts["order_ok"], counts["order_notes"]),
        "distinct_values": distinct,
        "consistent_values": counts["consistent"],
        "consistency_rate": _rate(counts["consistent"], distinct),
        "patients_with_multiple_notes": sum(1 for n in by_patient.values() if len(n) > 1),
    }


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _measure_note(
    engine: SurrogateEngine,
    note: Note,
    pid: str,
    mapping: dict[tuple[str, str], set[str]],
    counts: dict[str, int],
) -> None:
    true_day_first = note.date_order != "mdy"
    date_texts = [note.text[s.start : s.end] for s in note.spans if s.category is Category.DATE]
    if any(is_numeric_date(t) for t in date_texts):
        counts["order_notes"] += 1
        counts["order_ok"] += engine.note_day_first(date_texts) == true_day_first
    _, reps = engine.replace(note.text, note.spans, patient_key=pid)
    pairs = []
    for rep in reps:
        original = note.text[rep.start : rep.end]
        mapping[(str(rep.category), original)].add(rep.surrogate)
        if rep.category is not Category.DATE:
            continue
        counts["dates"] += 1
        counts["shifted"] += 1 if rep.shifted else 0
        before = parse_date(normalise_confusables(original), day_first=true_day_first)
        after = parse_date(rep.surrogate, day_first=true_day_first)
        if before and after and before.style not in PARTIAL_STYLES:
            pairs.append((before.value, after.value))
    for (b1, a1), (b2, a2) in zip(pairs, pairs[1:], strict=False):
        counts["intervals"] += 1
        counts["intervals_ok"] += 1 if (a2 - a1) == (b2 - b1) else 0


def evaluate_fresh(redactor: Redactor, seed: int, n_patients: int) -> dict[str, object]:
    """Shipped ensemble and strict mode on the test split of an independently seeded corpus."""
    test = generate_corpus(GeneratorConfig(seed=seed, n_patients=n_patients))["test"]
    out: dict[str, object] = {"seed": seed, "notes": len(test), "spans": sum(len(n.spans) for n in test)}
    for name, strict in (("ensemble", False), ("ensemble_strict", True)):
        out[name] = evaluate(
            test, [redactor.detect(n.text, strict=strict, use=DEFAULT_DETECTORS) for n in test]
        ).to_dict()
    return out


def run(
    cfg: GeneratorConfig,
    model_dir: Path = MODEL_DIR,
    data_dir: Path = DATA_DIR,
    runs: int = 3,
    use_spacy: bool = True,
    fresh_seed: int = FRESH_SEED,
) -> dict[str, object]:
    started = time.perf_counter()
    ensure_artifacts(cfg, model_dir, data_dir)
    corpus, corpus_file = build_or_load(cfg, data_dir)
    redactor = Redactor.load(model_dir, secret="benchmark-secret", use_spacy=use_spacy)
    redactor.default_use = DEFAULT_DETECTORS  # spaCy is loaded only for its own rows
    train_info = (
        json.loads((model_dir / "train_info.json").read_text(encoding="utf-8"))
        if (model_dir / "train_info.json").exists()
        else {}
    )
    systems = evaluate_systems(redactor, corpus["dev"], corpus["test"])
    throughput = measure_throughput(redactor, corpus["test"], runs)
    surrogates = measure_surrogates(redactor, corpus["test"])
    fresh = evaluate_fresh(redactor, fresh_seed, cfg.n_patients)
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
            "name_pools": get_lexicon().pool_sizes(),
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
        "fresh_seed": fresh,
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
    lines += [_system_row(name, r) for name, r in systems.items()]  # type: ignore[union-attr]
    fresh = results.get("fresh_seed")
    if fresh:
        lines += [
            "",
            f"Fresh corpus, seed {fresh['seed']}, generated only for this measurement and never inspected during development "  # type: ignore[index]
            f"(test split: {fresh['notes']} notes, {fresh['spans']} gold spans):",  # type: ignore[index]
            "",
            "| System | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked spans | Leaked notes | Over-redaction |",
            "|---|---|---|---|---|---|---|---|",
            _system_row("ensemble", fresh["ensemble"]),  # type: ignore[index]
            _system_row("ensemble_strict", fresh["ensemble_strict"]),  # type: ignore[index]
        ]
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
    lines += _timing_and_surrogate_lines(tp, sg)
    return "\n".join(lines) + "\n"


def _timing_and_surrogate_lines(tp: dict[str, object], sg: dict[str, object]) -> list[str]:
    lines = [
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
        t = tp[key]  # type: ignore[index]
        lines.append(f"| {key} | {t['seconds']} | {t['notes_per_second']} | {t['chars_per_second']} |")  # type: ignore[index]
    lines += [
        "",
        "Surrogates (gold spans, test split): "
        f"{sg['dates_shifted']}/{sg['date_spans']} dates shifted in their original format ({_pct(sg['shift_success_rate'])}), "  # type: ignore[arg-type]
        f"{sg['dates_masked_unparseable']} masked as unparseable; intervals preserved {sg['intervals_preserved']}/{sg['interval_pairs']} ({_pct(sg['interval_preservation_rate'])}); "  # type: ignore[arg-type]
        f"value-to-surrogate consistency {sg['consistent_values']}/{sg['distinct_values']} ({_pct(sg['consistency_rate'])}) across {sg['patients_with_multiple_notes']} patients with several notes.",  # type: ignore[arg-type]
    ]
    return lines


def _system_row(name: str, r: dict[str, object]) -> str:
    s, rl, lk, ov = r["strict"]["micro"], r["relaxed"]["micro"], r["leakage"], r["over_redaction"]  # type: ignore[index]
    return (
        f"| {name} | {_f(s['precision'])} | {_f(s['recall'])} | {_f(s['f1'])} | {_f(rl['f1'])} | "  # type: ignore[index]
        f"{lk['leaked_spans']}/{lk['gold_spans']} ({_pct(lk['span_rate'])}) | "  # type: ignore[index]
        f"{lk['leaked_notes']}/{lk['notes']} ({_pct(lk['note_rate'])}) | {_pct(ov['token_rate'])} |"  # type: ignore[index]
    )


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
        "--fresh-seed", type=int, default=FRESH_SEED, help="seed of the never-inspected corpus"
    )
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
        args.fresh_seed,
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
