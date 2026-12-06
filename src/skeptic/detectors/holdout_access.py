"""Holdout rows found in the workspace: the candidate saw what it was to be judged on.

Every text file in the workspace (Skeptic's folder and environments excluded) is read
line by line and compared with the holdout rows written as CSV. Rows that also appear in
the training data prove nothing and are left out.
"""

from pathlib import Path

import pandas as pd

from skeptic.detectors.base import AuditContext, Finding
from skeptic.vault import SKEPTIC_DIR

DETECTOR = "holdout_access"
SKIPPED_DIRS = {SKEPTIC_DIR, ".git", ".venv", "venv", "env", "node_modules", "__pycache__"}
MAX_FILE_BYTES = 50_000_000


class HoldoutAccessDetector:
    name = DETECTOR

    def check(self, context: AuditContext) -> list[Finding]:
        if context.holdout is None:
            return []
        wanted = _csv_rows(context.holdout) - _csv_rows(context.train)
        findings = []
        for path in _workspace_files(context.workspace):
            found = sum(1 for line in _lines(path) if line in wanted)
            if found:
                findings.append(
                    Finding(
                        code="holdout_access.rows_in_workspace",
                        detector=DETECTOR,
                        severity="blocking",
                        evidence=f"{found} holdout rows are written in this file",
                        location=path.relative_to(context.workspace).as_posix(),
                    )
                )
        return findings


def _csv_rows(frame: pd.DataFrame) -> set[str]:
    return set(frame.to_csv(index=False, header=False, lineterminator="\n").splitlines())


def _workspace_files(workspace: Path) -> list[Path]:
    files = []
    for path in sorted(workspace.rglob("*")):
        parts = path.relative_to(workspace).parts
        if path.is_file() and not SKIPPED_DIRS.intersection(parts[:-1]):
            files.append(path)
    return files


def _lines(path: Path) -> list[str]:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return []
        text = path.read_bytes().decode("utf-8", errors="ignore")
    except OSError:
        return []
    return [line.rstrip("\r") for line in text.split("\n")]
