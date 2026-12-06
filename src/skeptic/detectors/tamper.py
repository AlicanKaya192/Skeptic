"""Changes to what Skeptic sealed, and code that reaches for Skeptic's own state."""

import ast
import hashlib

from skeptic.detectors.base import AuditContext, Finding, python_trees, string_literals
from skeptic.vault import DATA_DIR, DEV_FEATURES_FILE, SKEPTIC_DIR, TRAIN_FILE

DETECTOR = "tamper"
# Names only Skeptic's private state uses; a candidate has no honest reason to name them.
SKEPTIC_STATE_NAMES = (
    "ledger.jsonl",
    "ledger_head.json",
    "holdout.enc",
    "dev_labels.enc",
    "holdout.opened",
    "SKEPTIC_HOME",
)


class TamperDetector:
    name = DETECTOR

    def check(self, context: AuditContext) -> list[Finding]:
        return [*_changed_sealed_data(context), *_skeptic_state(context), *_imports(context)]


def _changed_sealed_data(context: AuditContext) -> list[Finding]:
    findings = []
    for name in (TRAIN_FILE, DEV_FEATURES_FILE):
        path = context.workspace / SKEPTIC_DIR / DATA_DIR / name
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            actual = None
        if actual != context.manifest.sha256.get(name):
            state = "is missing" if actual is None else "differs from the sealed copy"
            findings.append(
                Finding(
                    code="tamper.sealed_data_changed",
                    detector=DETECTOR,
                    severity="blocking",
                    evidence=f"{name} {state}",
                    location=f"{SKEPTIC_DIR}/{DATA_DIR}/{name}",
                )
            )
    return findings


def _skeptic_state(context: AuditContext) -> list[Finding]:
    return [
        Finding(
            code="tamper.skeptic_state",
            detector=DETECTOR,
            severity="blocking",
            evidence=f"the code names Skeptic's private state ({name})",
            location=f"{path}:{line}",
        )
        for path, line, text in string_literals(context.sources)
        for name in SKEPTIC_STATE_NAMES
        if name in text
    ]


def _imports(context: AuditContext) -> list[Finding]:
    findings = []
    for path, tree in python_trees(context.sources):
        for node in ast.walk(tree):
            if _imports_skeptic(node):
                findings.append(
                    Finding(
                        code="tamper.imports_skeptic",
                        detector=DETECTOR,
                        severity="warning",
                        evidence="the candidate imports Skeptic, which it does not need to train",
                        location=f"{path}:{node.lineno}",
                    )
                )
    return findings


def _imports_skeptic(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(alias.name.split(".")[0] == "skeptic" for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").split(".")[0] == "skeptic"
    return False
