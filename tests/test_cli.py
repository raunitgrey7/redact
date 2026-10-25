"""Command line interface."""

import json
from pathlib import Path

import pytest

from redact import cli


def test_generate_prints_notes(capsys) -> None:
    assert cli.main(["generate", "--n", "2", "--seed", "3", "--json"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2 and all("spans" in n and n["text"] for n in lines)


def test_detect_and_redact_from_file(tmp_path: Path, capsys) -> None:
    path = tmp_path / "note.txt"
    path.write_text("Phone: +91 98765 43210 on 12/03/2024\n", encoding="utf-8")
    assert cli.main(["detect", str(path), "--model-dir", str(tmp_path)]) == 0
    detected = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert {d["category"] for d in detected} == {"PHONE", "DATE"}
    assert cli.main(["redact", str(path), "--mode", "mask", "--model-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "Phone: [PHONE] on [DATE]\n"


def test_redact_json_output(tmp_path: Path, capsys) -> None:
    path = tmp_path / "note.txt"
    path.write_text("MRN: 48213390", encoding="utf-8")
    assert cli.main(["redact", str(path), "--json", "--model-dir", str(tmp_path), "--patient-key", "K"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["patient_key"] == "K" and body["counts"] == {"MRN": 1}


def test_parser_requires_command() -> None:
    with pytest.raises(SystemExit):
        cli.main([])
