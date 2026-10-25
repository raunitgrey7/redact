"""Hash-chained audit log."""

import json
from pathlib import Path

from redact.audit import GENESIS, AuditLog


def test_chain_links_and_verifies(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "a.jsonl")
    first = log.record({"kind": "batch", "notes": 1})
    second = log.record({"kind": "batch", "notes": 2})
    assert first["prev_hash"] == GENESIS and second["prev_hash"] == first["hash"]
    assert log.verify() == {"ok": True, "entries": 2, "first_bad_index": None}


def test_reopen_continues_chain(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    AuditLog(path).record({"kind": "batch"})
    again = AuditLog(path)
    entry = again.record({"kind": "stream"})
    assert entry["prev_hash"] == again.entries()[0]["hash"] and again.verify()["ok"]


def test_tamper_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    log = AuditLog(path)
    for i in range(3):
        log.record({"kind": "batch", "notes": i})
    lines = path.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["notes"] = 99
    lines[1] = json.dumps(tampered)
    path.write_text("\n".join(lines) + "\n")
    assert AuditLog(path).verify() == {"ok": False, "entries": 1, "first_bad_index": 1}


def test_tail_limits_entries(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(5):
        log.record({"i": i})
    assert [e["i"] for e in log.tail(2)] == [3, 4]
