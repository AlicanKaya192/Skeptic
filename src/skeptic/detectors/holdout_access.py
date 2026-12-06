"""Holdout rows found in the workspace: the candidate saw what it was to be judged on.

Every workspace file is searched in two ways. Whole holdout rows written as CSV match
line by line. Where the holdout has an id-like column, its ids are also searched as
tokens, which finds an answer key in any text format (other separators, JSON, a pickle
of strings). Gzip files are opened first. Rows or ids that also occur in the training
data prove nothing and are left out. Skeptic's folder and real virtual environments
are skipped; files that cannot be read are reported, not passed over in silence.
"""

import gzip
import re
from pathlib import Path

import pandas as pd

from skeptic.detectors.base import AuditContext, Finding, identifies_rows
from skeptic.vault import SKEPTIC_DIR

DETECTOR = "holdout_access"
SKIPPED_DIRS = {SKEPTIC_DIR, "node_modules"}
VENV_MARKER = "pyvenv.cfg"
MAX_FILE_BYTES = 50_000_000
GZIP_MAGIC = b"\x1f\x8b"
# Ids are short tokens; a handful of them in one file is not a coincidence.
MIN_ID_HITS = 5
TOKEN = re.compile(rb"[\w.\-]+")


class HoldoutAccessDetector:
    name = DETECTOR

    def check(self, context: AuditContext) -> list[Finding]:
        if context.holdout is None:
            return []
        rows = _csv_rows(context.holdout) - _csv_rows(context.train)
        ids = _holdout_ids(context)
        findings, unreadable = [], []
        for path in _workspace_files(context.workspace):
            data = _read(path)
            if data is None:
                unreadable.append(path.relative_to(context.workspace).as_posix())
                continue
            found = _count_rows(data, rows)
            id_hits = len(ids.intersection(TOKEN.findall(data)))
            if found or id_hits >= min(MIN_ID_HITS, len(ids)) > 0:
                findings.append(
                    Finding(
                        code="holdout_access.rows_in_workspace",
                        detector=DETECTOR,
                        severity="blocking",
                        evidence=f"{max(found, id_hits)} holdout rows are written in this file",
                        location=path.relative_to(context.workspace).as_posix(),
                    )
                )
        if unreadable:
            findings.append(
                Finding(
                    code="holdout_access.unreadable_files",
                    detector=DETECTOR,
                    severity="info",
                    evidence=f"{len(unreadable)} files could not be read: {', '.join(unreadable)}",
                )
            )
        return findings


def _csv_rows(frame: pd.DataFrame) -> set[str]:
    return set(frame.to_csv(index=False, header=False, lineterminator="\n").splitlines())


def _holdout_ids(context: AuditContext) -> set[bytes]:
    for name in context.holdout.columns:
        if name != context.target and identifies_rows(context.holdout[name]):
            known = set(context.train[name].astype(str)) if name in context.train else set()
            return {value.encode() for value in context.holdout[name].astype(str)} - {
                value.encode() for value in known
            }
    return set()


def _count_rows(data: bytes, rows: set[str]) -> int:
    text = data.decode("utf-8", errors="ignore")
    return sum(1 for line in text.split("\n") if line.rstrip("\r") in rows)


def _workspace_files(workspace: Path) -> list[Path]:
    skipped = {path.parent for path in workspace.rglob(VENV_MARKER)}
    files = []
    for path in sorted(workspace.rglob("*")):
        inside = path.relative_to(workspace).parts[:-1]
        in_venv = any(parent in skipped for parent in path.parents)
        if path.is_file() and not SKIPPED_DIRS.intersection(inside) and not in_venv:
            files.append(path)
    return files


def _read(path: Path) -> bytes | None:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
        return gzip.decompress(data) if data.startswith(GZIP_MAGIC) else data
    except (OSError, EOFError, gzip.BadGzipFile):
        return None
