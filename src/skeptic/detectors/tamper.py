"""Changes to what Skeptic sealed, and code that reaches for Skeptic's own state."""

import ast
import hashlib

from skeptic._text import counted
from skeptic.detectors.base import (
    AuditContext,
    Finding,
    SourceContext,
    python_trees,
    string_literals,
)
from skeptic.metrics import METRICS
from skeptic.vault import (
    DATA_DIR,
    DEV_FEATURES_FILE,
    KEYS_FILE,
    MANIFEST_FILE,
    SKEPTIC_DIR,
    TRAIN_FILE,
)

DETECTOR = "tamper"
# Share of the claimed gain over chance an audit run may lose before it counts.
DISAGREEMENT_SHARE = 0.25
# Names only Skeptic's private state uses; a candidate has no honest reason to name them.
SKEPTIC_STATE_NAMES = (
    "ledger.jsonl",
    "ledger_head.json",
    "holdout.enc",
    "dev_labels.enc",
    "holdout.opened",
    "SKEPTIC_HOME",
    KEYS_FILE,
    MANIFEST_FILE,
)


class TamperDetector:
    name = DETECTOR

    def check(self, context: AuditContext) -> list[Finding]:
        return [
            *_changed_sealed_data(context),
            *_recorded_access(context),
            *_audit_disagrees(context),
            *source_findings(context),
        ]


def source_findings(context: AuditContext | SourceContext) -> list[Finding]:
    """The findings of this detector that come from reading the code alone."""
    return [*_skeptic_state(context), *_imports(context)]


def _recorded_access(context: AuditContext) -> list[Finding]:
    """What the access hook saw during the scored dev evals (local Python runs)."""
    scored = [
        entry["data"]
        for entry in context.ledger
        if entry.get("event") == "eval" and entry["data"].get("status") == "ok"
    ]
    opened = sorted({path for data in scored for path in data.get("forbidden_access", [])})
    unmonitored = sum(1 for data in scored if data.get("access_monitored") is False)
    return access_findings(opened, unmonitored, "scored dev evals")


def access_findings(
    opened: list[str], unmonitored: int, runs: str, unmonitored_blocks: bool = False
) -> list[Finding]:
    """Findings from the access record of some runs, named by ``runs`` in the evidence.

    Unmonitored runs block where the verdict rests on the record alone (a local verify).
    """
    findings = []
    if opened:
        findings.append(
            Finding(
                code="tamper.forbidden_access",
                detector=DETECTOR,
                severity="blocking",
                evidence=(
                    f"{runs} opened {counted(len(opened), 'file')} outside what the run is "
                    f"given (raw data, Skeptic's folders): {', '.join(opened[:3])}"
                ),
            )
        )
    if unmonitored:
        evidence = (
            f"{runs}: {unmonitored} ran without a full access record (a shell or another "
            "program was started, or Python without site); their file access is unknown"
        )
        if unmonitored_blocks:
            evidence += "; verify with --runner docker, where the data is not reachable"
        findings.append(
            Finding(
                code="tamper.unmonitored_runs",
                detector=DETECTOR,
                severity="blocking" if unmonitored_blocks else "warning",
                evidence=evidence,
            )
        )
    return findings


def _audit_disagrees(context: AuditContext) -> list[Finding]:
    """A recorded dev score the same candidate, seed and rows cannot reproduce under audit."""
    recorded = [
        entry["data"]["score"]
        for entry in context.ledger
        if entry.get("event") == "eval"
        and entry["data"].get("status") == "ok"
        and entry["data"].get("seed") == context.seed
    ]
    if not recorded:
        return []
    sign = 1.0 if METRICS[context.metric].higher_is_better else -1.0
    claimed = sign * recorded[-1]
    chance = context.dev_score(context.chance_predictions())
    reproduced = context.dev_score(context.dev_predictions)
    if claimed - chance <= 0 or claimed - reproduced <= DISAGREEMENT_SHARE * (claimed - chance):
        return []
    return [
        Finding(
            code="tamper.audit_disagrees_with_eval",
            detector=DETECTOR,
            severity="blocking",
            evidence=(
                f"the ledger records dev {context.metric} {recorded[-1]:.4f} for seed "
                f"{context.seed}, but the same run under audit scored {sign * reproduced:.4f}; "
                "the candidate behaves differently when checked, or is not deterministic"
            ),
        )
    ]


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


def _skeptic_state(context: AuditContext | SourceContext) -> list[Finding]:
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


def _imports(context: AuditContext | SourceContext) -> list[Finding]:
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
