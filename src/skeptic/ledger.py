"""Append-only event log whose entries are chained with HMAC-SHA256.

Each entry carries the MAC of the previous one. The key and the MAC of the last
entry (the head) live outside the workspace, so editing, deleting or rebuilding
entries inside the workspace breaks verification. An agent that can read the key
can still forge the chain; that limit is part of the threat model.
"""

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from skeptic import __version__
from skeptic._files import atomic_write_bytes

GENESIS_MAC = "0" * 64


@dataclass(frozen=True)
class _Head:
    seq: int
    mac: str


_EMPTY_HEAD = _Head(seq=0, mac=GENESIS_MAC)


class Ledger:
    def __init__(self, path: Path, key: bytes, head_path: Path) -> None:
        self.path = path
        self.head_path = head_path
        self._key = key

    def append(self, event: str, data: Mapping[str, object]) -> str:
        """Record ``event`` and return the new entry's MAC."""
        head = self._read_head()
        entry: dict[str, object] = {
            "seq": head.seq + 1,
            "time": datetime.now(UTC).isoformat(),
            "event": event,
            "data": dict(data),
            "skeptic_version": __version__,
            "prev": head.mac,
        }
        entry["mac"] = self._mac(entry)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(_canonical(entry) + "\n")
        self._write_head(_Head(seq=entry["seq"], mac=entry["mac"]))
        return entry["mac"]

    def verify_chain(self) -> bool:
        """True when every entry is intact, linked in order and ends at the recorded head."""
        try:
            head = self._read_head()
            entries = self._read_entries()
        except (OSError, ValueError, KeyError, TypeError):
            return False

        previous = _EMPTY_HEAD
        for entry in entries:
            if not self._is_valid_successor(entry, previous):
                return False
            previous = _Head(seq=entry["seq"], mac=entry["mac"])
        return previous == head

    def _is_valid_successor(self, entry: object, previous: _Head) -> bool:
        if not isinstance(entry, dict) or not isinstance(entry.get("mac"), str):
            return False
        body = {name: value for name, value in entry.items() if name != "mac"}
        return (
            hmac.compare_digest(entry["mac"], self._mac(body))
            and entry.get("seq") == previous.seq + 1
            and entry.get("prev") == previous.mac
        )

    def _read_entries(self) -> list[object]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def _read_head(self) -> _Head:
        if not self.head_path.exists():
            return _EMPTY_HEAD
        stored = json.loads(self.head_path.read_text(encoding="utf-8"))
        return _Head(seq=stored["seq"], mac=stored["mac"])

    def _write_head(self, head: _Head) -> None:
        payload = {"seq": head.seq, "mac": head.mac}
        atomic_write_bytes(self.head_path, _canonical(payload).encode("utf-8"))

    def _mac(self, body: Mapping[str, object]) -> str:
        return hmac.new(self._key, _canonical(body).encode("utf-8"), hashlib.sha256).hexdigest()


def _canonical(value: Mapping[str, object]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
