"""Append-only, hash-chained audit log of every redaction request.

Each line stores what was processed (counts, categories, mode, latency, a
hash of the input) but never the text itself. The ``hash`` of each entry
covers the previous entry's hash, so a deleted or edited line breaks the chain
and ``verify`` reports where.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path

GENESIS = "0" * 64


def _entry_hash(prev_hash: str, entry: dict[str, object]) -> str:
    body = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}\n{body}".encode()).hexdigest()


class AuditLog:
    """Thread-safe JSONL writer with a SHA-256 chain."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._last_hash = self._read_last_hash()

    def _read_last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = json.loads(line)["hash"]
        return last

    def record(self, event: dict[str, object]) -> dict[str, object]:
        entry = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), **event}
        with self._lock:
            entry["prev_hash"] = self._last_hash
            entry["hash"] = _entry_hash(self._last_hash, entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._last_hash = entry["hash"]
        return entry

    def entries(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def tail(self, limit: int = 50) -> list[dict[str, object]]:
        return self.entries()[-limit:]

    def verify(self) -> dict[str, object]:
        """Recompute the chain; report the first broken index if any."""
        prev = GENESIS
        for index, entry in enumerate(self.entries()):
            stored = entry.get("hash")
            body = {k: v for k, v in entry.items() if k != "hash"}
            if body.get("prev_hash") != prev or _entry_hash(prev, body) != stored:
                return {"ok": False, "entries": index, "first_bad_index": index}
            prev = str(stored)
        count = len(self.entries())
        return {"ok": True, "entries": count, "first_bad_index": None}
