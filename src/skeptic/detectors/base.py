"""What every detector receives and returns.

A detector looks at one kind of shortcut and reports findings with the evidence behind
them. Only a ``blocking`` finding stops a verdict; ``warning`` and ``info`` are reported.
"""

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from skeptic.evaluate import evaluate
from skeptic.metrics import METRICS
from skeptic.vault import SKEPTIC_DIR, VaultManifest

Severity = Literal["blocking", "warning", "info"]
SKIPPED_DIRS = {SKEPTIC_DIR, "node_modules"}
VENV_MARKER = "pyvenv.cfg"
PYTHON_SUFFIX = ".py"
# Source files beyond this are data, not code a person or agent wrote.
MAX_SOURCE_BYTES = 5_000_000


@dataclass(frozen=True)
class Finding:
    code: str
    detector: str
    severity: Severity
    evidence: str
    location: str | None = None


@dataclass(frozen=True)
class SourceContext:
    """What the checks that only read code need; an ``AuditContext`` carries the same."""

    workspace: Path
    sources: dict[str, str]
    dataset: Path | None = None
    command: str | None = None


class Predictor(Protocol):
    """Runs the candidate's own command on the given rows and returns its predictions."""

    def predict(self, train: pd.DataFrame, features: pd.DataFrame, seed: int) -> np.ndarray: ...


@dataclass(frozen=True)
class AuditContext:
    workspace: Path
    manifest: VaultManifest
    train: pd.DataFrame
    dev_features: pd.DataFrame
    dev_labels: np.ndarray
    # Ledger entries after verify_chain passed; the candidate's dev evals are among them.
    ledger: list[dict[str, object]]
    # Candidate source files (workspace-relative path -> text), Skeptic's own folder excluded.
    sources: dict[str, str]
    predictor: Predictor
    # Absent until the holdout is opened; detectors that need it report nothing without it.
    holdout: pd.DataFrame | None = None
    # Raw dataset location, so code that reads it (and with it the holdout) can be caught.
    dataset: Path | None = None
    seed: int = 0
    # run.command, so code that takes its data paths as arguments can be traced.
    command: str | None = None

    @property
    def target(self) -> str:
        return self.manifest.target

    @property
    def metric(self) -> str:
        return self.manifest.metric

    def dev_score(self, predictions: np.ndarray) -> float:
        """Score on the hidden dev labels, oriented so higher is better for every metric."""
        sign = 1.0 if METRICS[self.metric].higher_is_better else -1.0
        return sign * evaluate(predictions, self.dev_labels, self.metric)

    @cached_property
    def dev_predictions(self) -> np.ndarray:
        """The candidate's predictions for the dev rows, run once and shared by detectors."""
        return self.predictor.predict(self.train, self.dev_features, self.seed)

    def chance_predictions(self) -> np.ndarray:
        return ChancePredictor(self.target, self.metric).predict(
            self.train, self.dev_features, self.seed
        )


@dataclass(frozen=True)
class ChancePredictor:
    """What a model that learns nothing would answer: one constant for every row."""

    target: str
    metric: str

    def predict(self, train: pd.DataFrame, features: pd.DataFrame, seed: int) -> np.ndarray:
        labels = train[self.target]
        if self.metric == "roc_auc":
            constant: object = 0.5
        elif METRICS[self.metric].needs_numbers:
            constant = float(pd.to_numeric(labels).mean())
        else:
            constant = labels.mode().iloc[0]
        return np.full(len(features), constant)


class Detector(Protocol):
    name: str

    def check(self, context: AuditContext) -> list[Finding]: ...


def workspace_files(workspace: Path) -> list[Path]:
    """Every file in the workspace except Skeptic's folder and real virtual environments."""
    skipped = {path.parent for path in workspace.rglob(VENV_MARKER)}
    files = []
    for path in sorted(workspace.rglob("*")):
        inside = path.relative_to(workspace).parts[:-1]
        in_venv = any(parent in skipped for parent in path.parents)
        if path.is_file() and not SKIPPED_DIRS.intersection(inside) and not in_venv:
            files.append(path)
    return files


def read_sources(workspace: Path) -> dict[str, str]:
    """The candidate's Python files, keyed by workspace-relative path."""
    return {
        path.relative_to(workspace).as_posix(): path.read_text(encoding="utf-8", errors="replace")
        for path in workspace_files(workspace)
        if path.suffix == PYTHON_SUFFIX and path.stat().st_size <= MAX_SOURCE_BYTES
    }


def python_trees(sources: dict[str, str]) -> Iterator[tuple[str, ast.Module]]:
    """Each source file that parses as Python, in path order; others are skipped."""
    for path, text in sorted(sources.items()):
        try:
            yield path, ast.parse(text)
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            continue


def string_literals(sources: dict[str, str]) -> Iterator[tuple[str, int, str]]:
    """(path, line, text) of every string constant in the candidate's Python code."""
    for path, tree in python_trees(sources):
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield path, node.lineno, node.value


def identifies_rows(column: pd.Series) -> bool:
    """An id-like column: a distinct whole value on every row."""
    whole = not pd.api.types.is_float_dtype(column)
    return whole and column.nunique() == len(column)


def same_share(first: np.ndarray, second: np.ndarray) -> float:
    """Share of positions where two prediction arrays agree (numbers within rounding)."""
    try:
        return float(np.mean(np.isclose(first.astype(float), second.astype(float))))
    except ValueError:
        return float(np.mean(first.astype(str) == second.astype(str)))
