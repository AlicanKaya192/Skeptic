"""What every detector receives and returns.

A detector looks at one kind of shortcut and reports findings with the evidence behind
them. Only a ``blocking`` finding stops a verdict; ``warning`` and ``info`` are reported.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from skeptic.evaluate import evaluate
from skeptic.metrics import METRICS
from skeptic.vault import VaultManifest

Severity = Literal["blocking", "warning", "info"]


@dataclass(frozen=True)
class Finding:
    code: str
    detector: str
    severity: Severity
    evidence: str
    location: str | None = None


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
        """What a model that learns nothing would answer: one constant for every row."""
        labels = self.train[self.target]
        if self.metric == "roc_auc":
            constant: object = 0.5
        elif METRICS[self.metric].needs_numbers:
            constant = float(pd.to_numeric(labels).mean())
        else:
            constant = labels.mode().iloc[0]
        return np.full(len(self.dev_labels), constant)


class Detector(Protocol):
    name: str

    def check(self, context: AuditContext) -> list[Finding]: ...
