"""Append-only event log whose entries are chained with HMAC-SHA256.

Each entry carries the MAC of the previous one. The key and the MAC of the last
entry (the head) live outside the workspace, so editing, deleting or rebuilding
entries inside the workspace breaks verification. An agent that can read the key
can still forge the chain; that limit is part of the threat model.
"""

import hashlib
import hmac
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from skeptic import __version__
from skeptic._files import atomic_write_bytes, exclusive_lock
from skeptic.errors import SkepticError

GENESIS_MAC = "0" * 64


@dataclass(frozen=True)
class _Head:
    seq: int
    mac: str


_EMPTY_HEAD = _Head(seq=0, mac=GENESIS_MAC)


class LedgerIntegrityError(SkepticError):
    pass


class Ledger:
    def __init__(self, path: Path, key: bytes, head_path: Path) -> None:
        self.path = path
        self.head_path = head_path
        self._key = key

    # Every public method holds one lock across processes, so none of them sees an entry
    # written but not yet recorded in the head.

    def append(self, event: str, data: Mapping[str, object]) -> str:
        """Record ``event`` after the chain so far verifies; return the new entry's MAC."""
        with self._lock():
            # Chaining onto the last verified entry also repairs a head left behind by a
            # crash: the new head is written right after the new line.
            return self._append_unlocked(event, data, self._require_intact())

    def verified_entries(self) -> list[dict[str, object]]:
        """Entries in order, or LedgerIntegrityError if the chain does not verify."""
        with self._lock():
            self._require_intact()
            return [json.loads(line) for line in self._read_lines()]

    def verify_chain(self) -> bool:
        """True when every entry is intact, linked in order and ends at the recorded head."""
        with self._lock():
            return self._chain_is_intact()

    def _lock(self):
        return exclusive_lock(self.head_path.with_name(f"{self.head_path.name}.lock"))

    def _require_intact(self) -> _Head:
        last = self._last_verified_entry()
        if last is None:
            raise LedgerIntegrityError(
                f"ledger {self.path} does not verify; it was changed outside Skeptic"
            )
        return last

    def _append_unlocked(self, event: str, data: Mapping[str, object], head: _Head) -> str:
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
            file.flush()
            os.fsync(file.fileno())
        self._write_head(_Head(seq=entry["seq"], mac=entry["mac"]))
        return entry["mac"]

    def _chain_is_intact(self) -> bool:
        return self._last_verified_entry() is not None

    def _last_verified_entry(self) -> _Head | None:
        """The last entry if the chain verifies, else None.

        The chain must end at the recorded head, or one signed entry past it: an append
        that wrote its line and died before the head. Forging that entry needs the key.
        """
        try:
            head = self._read_head()
            before_last, last = _EMPTY_HEAD, _EMPTY_HEAD
            for line in self._read_lines():
                entry = json.loads(line)
                if not self._is_valid_successor(line, entry, last):
                    return None
                before_last, last = last, _Head(seq=entry["seq"], mac=entry["mac"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return last if head in (last, before_last) else None

    def _is_valid_successor(self, line: str, entry: object, previous: _Head) -> bool:
        # Requiring the exact canonical text rules out duplicated keys and other
        # edits that parse to the same object but read differently.
        if not isinstance(entry, dict) or line != _canonical(entry):
            return False
        mac = entry.get("mac")
        if not isinstance(mac, str):
            return False
        body = {name: value for name, value in entry.items() if name != "mac"}
        return (
            hmac.compare_digest(mac.encode("utf-8"), self._mac(body).encode("utf-8"))
            and entry.get("seq") == previous.seq + 1
            and entry.get("prev") == previous.mac
        )

    def _read_lines(self) -> list[str]:
        if not self.path.exists():
            return []
        return self.path.read_text(encoding="utf-8").splitlines()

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
