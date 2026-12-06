import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from skeptic import __version__
from skeptic.ledger import Ledger, LedgerIntegrityError


@pytest.fixture
def ledger(tmp_path):
    return Ledger(
        path=tmp_path / "workspace" / "ledger.jsonl",
        key=secrets.token_bytes(32),
        head_path=tmp_path / "home" / "ledger_head.json",
    )


def read_entries(ledger):
    return [json.loads(line) for line in ledger.path.read_text(encoding="utf-8").splitlines()]


def write_entries(ledger, entries):
    lines = [json.dumps(entry) for entry in entries]
    ledger.path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_empty_ledger_verifies(ledger):
    assert ledger.verify_chain() is True


def test_appended_entries_verify(ledger):
    ledger.append("vault_sealed", {"rows": 10})
    ledger.append("eval", {"score": 0.5})

    assert ledger.verify_chain() is True


def test_entries_are_numbered_linked_and_record_skeptic_version(ledger):
    first = ledger.append("vault_sealed", {})
    ledger.append("eval", {})

    entries = read_entries(ledger)

    assert [entry["seq"] for entry in entries] == [1, 2]
    assert entries[0]["mac"] == first
    assert entries[1]["prev"] == first
    assert {entry["skeptic_version"] for entry in entries} == {__version__}


def test_edited_entry_fails_verification(ledger):
    ledger.append("eval", {"score": 0.5})
    ledger.append("eval", {"score": 0.6})
    entries = read_entries(ledger)
    entries[0]["data"]["score"] = 0.9
    write_entries(ledger, entries)

    assert ledger.verify_chain() is False


def test_deleted_last_entry_fails_verification(ledger):
    ledger.append("eval", {"score": 0.5})
    ledger.append("holdout_opened", {"candidate": "c1"})
    write_entries(ledger, read_entries(ledger)[:-1])

    assert ledger.verify_chain() is False


def test_chain_rebuilt_without_key_fails_verification(ledger):
    ledger.append("eval", {"score": 0.5})
    forger = Ledger(path=ledger.path, key=secrets.token_bytes(32), head_path=ledger.head_path)
    ledger.path.unlink()
    forger.head_path.unlink()
    forger.append("eval", {"score": 0.9})

    assert ledger.verify_chain() is False


def test_missing_ledger_file_with_recorded_head_fails_verification(ledger):
    ledger.append("eval", {})
    ledger.path.unlink()

    assert ledger.verify_chain() is False


def test_non_hex_mac_fails_verification_without_raising(ledger):
    ledger.append("eval", {})
    entries = read_entries(ledger)
    entries[0]["mac"] = "ğ"
    write_entries(ledger, entries)

    assert ledger.verify_chain() is False


def test_line_with_a_duplicated_key_fails_verification(ledger):
    ledger.append("eval", {})
    line = ledger.path.read_text(encoding="utf-8").rstrip("\n")
    ledger.path.write_text('{"event":"holdout_opened",' + line[1:] + "\n", encoding="utf-8")

    assert ledger.verify_chain() is False


def test_malformed_line_fails_verification(ledger):
    ledger.append("eval", {})
    with ledger.path.open("a", encoding="utf-8") as file:
        file.write("not json\n")

    assert ledger.verify_chain() is False


def test_concurrent_appends_keep_one_unbroken_chain(ledger):
    writers, appends_each = 8, 25

    def write_many(writer):
        for number in range(appends_each):
            ledger.append("eval", {"writer": writer, "n": number})

    with ThreadPoolExecutor(max_workers=writers) as pool:
        list(pool.map(write_many, range(writers)))

    assert ledger.verify_chain() is True
    assert len(read_entries(ledger)) == writers * appends_each


def test_verification_during_appends_never_reports_a_false_break(ledger):
    def append_some():
        # Spaced like real evals, so the verifying thread gets the lock in between.
        for number in range(30):
            ledger.append("eval", {"n": number})
            time.sleep(0.03)

    writer = threading.Thread(target=append_some)
    writer.start()
    results = []
    while writer.is_alive():
        results.append(ledger.verify_chain())
    writer.join()

    assert len(results) > 5
    assert all(results)


def test_entries_of_a_broken_chain_are_refused(ledger):
    ledger.append("eval", {"n": 1})
    ledger.path.write_text("not json\n", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError):
        ledger.verified_entries()


def crash_after_writing_the_line(ledger):
    """Append one entry, then put the head back as if the process died before writing it."""
    head_before = ledger.head_path.read_bytes()
    ledger.append("eval", {"n": "lost head"})
    ledger.head_path.write_bytes(head_before)


def test_entry_written_before_a_crash_is_recovered(ledger):
    ledger.append("eval", {"n": 1})
    crash_after_writing_the_line(ledger)

    assert ledger.verify_chain() is True
    ledger.append("eval", {"n": 3})
    assert ledger.verify_chain() is True
    assert [entry["seq"] for entry in ledger.verified_entries()] == [1, 2, 3]


def test_two_entries_beyond_the_head_are_not_recovered(ledger):
    ledger.append("eval", {"n": 1})
    head_before = ledger.head_path.read_bytes()
    ledger.append("eval", {"n": 2})
    ledger.append("eval", {"n": 3})
    ledger.head_path.write_bytes(head_before)

    assert ledger.verify_chain() is False


def test_unsigned_entry_beyond_the_head_is_not_recovered(ledger):
    ledger.append("eval", {"n": 1})
    crash_after_writing_the_line(ledger)
    entries = read_entries(ledger)
    entries[-1]["data"] = {"n": "forged"}
    write_entries(ledger, entries)

    assert ledger.verify_chain() is False
