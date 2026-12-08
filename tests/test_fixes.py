"""The "What to do" table stays in step with the finding codes the source can produce."""

import ast
from pathlib import Path

import skeptic
from skeptic.detectors.fixes import EVIDENCE_ONLY, FIXES
from skeptic.verdict import NOT_VERIFIED
from skeptic.verify import _record
from test_verdict import verdict

SOURCE = Path(skeptic.__file__).parent
# What verify writes (gap since 0.3); the advice lives in the report only.
VERIFY_EVENT_FIELDS = {
    "status",
    "label",
    "reason",
    "metric",
    "baseline",
    "dev_evals",
    "claimed_gain",
    "gain",
    "low",
    "high",
    "runner",
    "isolated",
    "holdout_opened",
    "blocking",
    "gap",
}


def _assigned_texts(function: ast.AST, name: str) -> set[str]:
    """Every string a ``name = ...`` or ``name, other = ..., ...`` in ``function`` gives."""
    texts = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                values = [node.value]
            elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                names = [e.id if isinstance(e, ast.Name) else None for e in target.elts]
                values = [node.value.elts[names.index(name)]] if name in names else []
            else:
                continue
            texts.update(v.value for v in values if isinstance(v, ast.Constant))
    return texts


def _code_texts(call: ast.Call, function: ast.AST) -> set[str]:
    """The code strings one ``Finding(code=...)`` call can carry, f-string parts resolved."""
    (code,) = (kw.value for kw in call.keywords if kw.arg == "code")
    if isinstance(code, ast.Constant):
        return {code.value}
    assert isinstance(code, ast.JoinedStr), ast.dump(code)
    [prefix, hole] = code.values
    assert isinstance(prefix, ast.Constant) and isinstance(hole.value, ast.Name)
    suffixes = _assigned_texts(function, hole.value.id)
    assert suffixes, f"could not resolve {hole.value.id!r} in a Finding code"
    return {prefix.value + suffix for suffix in suffixes}


def _can_block(call: ast.Call) -> bool:
    (severity,) = (kw.value for kw in call.keywords if kw.arg == "severity")
    return any(isinstance(n, ast.Constant) and n.value == "blocking" for n in ast.walk(severity))


def produced_codes() -> tuple[set[str], set[str]]:
    """(every finding code, the codes that can block) found in the source of skeptic."""
    every, blocking = set(), set()
    for path in SOURCE.rglob("*.py"):
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(function, ast.FunctionDef):
                continue
            for call in ast.walk(function):
                if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "Finding":
                    texts = _code_texts(call, function)
                    every |= texts
                    blocking |= texts if _can_block(call) else set()
    return every, blocking


def test_the_scan_finds_plain_and_built_up_codes():
    every, blocking = produced_codes()

    assert "leakage.reads_raw_dataset" in blocking
    assert "tamper.unmonitored_runs" in blocking
    assert "leakage.time_column_not_used" in every  # built from f"leakage.{code}"
    assert "leakage.path_outside_workspace" in every
    assert "seed.many_seeds_tried" in every


def test_every_advice_is_for_a_code_the_source_produces():
    every, _ = produced_codes()

    assert set(FIXES) <= every
    assert every >= EVIDENCE_ONLY


def test_every_blocking_code_has_advice_or_says_its_evidence_does():
    _, blocking = produced_codes()

    assert blocking <= set(FIXES) | EVIDENCE_ONLY
    assert not set(FIXES) & EVIDENCE_ONLY


def test_context_dependent_advice_stays_in_the_evidence():
    assert {
        "tamper.unmonitored_runs",
        "leakage.time_column_not_used",
        "leakage.group_column_not_used",
    } <= EVIDENCE_ONLY


def test_advice_is_one_plain_sentence_without_paths_or_names():
    for code, text in FIXES.items():
        assert text.endswith("."), code
        assert ". " not in text and "\n" not in text, code
        assert not any(mark in text for mark in "/\\:~|<"), code


def test_uses_eval_rows_advice_names_both_causes():
    text = FIXES["leakage.uses_eval_rows"].lower()

    assert "fit" in text
    assert "determin" in text


class _Ledger:
    def __init__(self):
        self.events = []

    def append(self, event, data):
        self.events.append((event, data))


def test_the_verify_event_in_the_ledger_keeps_its_fields_and_adds_only_the_gap():
    ledger = _Ledger()

    _record(ledger, verdict(status=NOT_VERIFIED, opened=False))
    [(event, data)] = ledger.events

    assert event == "verify"
    assert set(data) == VERIFY_EVENT_FIELDS
