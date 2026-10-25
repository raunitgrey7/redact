"""Benchmark harness pieces: markdown rendering, README sync and the quality gate."""

import json
from pathlib import Path

from redact.bench import check, evaluate_systems, render_markdown, sync_readme


def _results(redactor, small_corpus) -> dict:
    systems = evaluate_systems(redactor, small_corpus["dev"][:10], small_corpus["test"][:10])
    return {
        "meta": {
            "corpus": {"test": {"notes": 10, "patients": 4, "spans": 100, "chars": 1000}},
            "seed": 7,
            "n_patients": 30,
            "platform": "test",
            "machine": "arm64",
            "python": "3.13",
            "generated_at": "now",
        },
        "systems": systems,
        "throughput": {
            "runs": 1,
            "chars": 1000,
            "rules_detect": {"seconds": 0.1, "notes_per_second": 100.0, "chars_per_second": 10000.0},
            "crf_detect": {"seconds": 0.1, "notes_per_second": 100.0, "chars_per_second": 10000.0},
            "ensemble_detect": {"seconds": 0.1, "notes_per_second": 100.0, "chars_per_second": 10000.0},
            "ensemble_redact_surrogate": {
                "seconds": 0.1,
                "notes_per_second": 100.0,
                "chars_per_second": 10000.0,
            },
            "ensemble_strict_redact": {
                "seconds": 0.1,
                "notes_per_second": 100.0,
                "chars_per_second": 10000.0,
            },
        },
        "surrogates": {
            "dates_shifted": 1,
            "date_spans": 1,
            "shift_success_rate": 1.0,
            "dates_masked_unparseable": 0,
            "intervals_preserved": 1,
            "interval_pairs": 1,
            "interval_preservation_rate": 1.0,
            "consistent_values": 1,
            "distinct_values": 1,
            "consistency_rate": 1.0,
            "patients_with_multiple_notes": 1,
        },
    }


def test_systems_include_strict_and_markdown_has_tables(redactor, small_corpus) -> None:
    results = _results(redactor, small_corpus)
    assert {"rules", "crf", "ensemble", "ensemble_strict"} <= set(results["systems"])
    md = render_markdown(results)
    assert "| ensemble_strict |" in md and "Per category, ensemble strict mode" in md and "| NAME | 1 |" in md


def test_sync_readme_replaces_block(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# x\n<!-- results:start -->\nold\n<!-- results:end -->\ntail\n")
    assert sync_readme("new table\n", readme) is True
    assert readme.read_text() == "# x\n<!-- results:start -->\nnew table\n<!-- results:end -->\ntail\n"
    assert sync_readme("new table\n", readme) is False


def test_check_gates(tmp_path: Path) -> None:
    results = {"systems": {"ensemble": {"strict": {"micro": {"f1": 0.9}}, "leakage": {"span_rate": 0.05}}}}
    gates = tmp_path / "thresholds.json"
    gates.write_text(
        json.dumps(
            {
                "systems.ensemble.strict.micro.f1": {"min": 0.8},
                "systems.ensemble.leakage.span_rate": {"max": 0.1},
            }
        )
    )
    assert check(results, gates) == []
    gates.write_text(json.dumps({"systems.ensemble.strict.micro.f1": {"min": 0.95}}))
    assert len(check(results, gates)) == 1


def test_fresh_seed_evaluation_uses_an_independent_corpus(redactor) -> None:
    from redact.bench import evaluate_fresh

    fresh = evaluate_fresh(redactor, seed=99, n_patients=6)
    assert fresh["seed"] == 99 and fresh["notes"] > 0 and fresh["spans"] > 0
    assert set(fresh) >= {"ensemble", "ensemble_strict"}
    strict, normal = fresh["ensemble_strict"]["leakage"], fresh["ensemble"]["leakage"]
    assert strict["leaked_spans"] <= normal["leaked_spans"]
