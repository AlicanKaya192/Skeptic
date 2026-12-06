"""Running the candidate's command on rows Skeptic chooses, for audits and reseeding.

Every run, a dev eval as much as an audit, gets its rows the same way: copies in a fresh
temporary folder outside the workspace, under the same file names. A candidate cannot
tell an audit from an eval by its paths. In a local run it can still compare contents
with the sealed files it can read; Docker hides those (plan §16.2, "not isolated").
"""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from skeptic._files import file_state
from skeptic.evaluate import PredictionsError, read_predictions
from skeptic.runner.base import CommandSpec, Limits, Runner, RunnerError, SplitView

TRAIN_FILE = "train.csv"
EVAL_FILE = "eval.csv"
STAGING_PREFIX = "skeptic-run-"
LINE_END = "\n"


@contextmanager
def staged_rows(train: pd.DataFrame, features: pd.DataFrame) -> Iterator[SplitView]:
    """The rows written to a fresh folder outside the workspace, removed afterwards."""
    with tempfile.TemporaryDirectory(prefix=STAGING_PREFIX) as folder:
        view = SplitView(train=Path(folder, TRAIN_FILE), features=Path(folder, EVAL_FILE))
        train.to_csv(view.train, index=False, lineterminator=LINE_END)
        features.to_csv(view.features, index=False, lineterminator=LINE_END)
        yield view


class CommandPredictor:
    def __init__(self, runner: Runner, spec: CommandSpec, limits: Limits) -> None:
        self._runner = runner
        self._spec = spec
        self._limits = limits

    def predict(self, train: pd.DataFrame, features: pd.DataFrame, seed: int) -> np.ndarray:
        before = file_state(self._spec.predictions)
        with staged_rows(train, features) as rows:
            result = self._runner.run(self._spec, rows, seed, self._limits)
        if result.status != "ok":
            raise RunnerError(
                f"an audit run of the candidate ended with status {result.status} "
                f"(exit code {result.exit_code}): {result.stderr[-500:].strip()}"
            )
        if file_state(self._spec.predictions) == before:
            raise PredictionsError(
                f"predictions file {self._spec.predictions} was not written by the audit run"
            )
        return read_predictions(self._spec.predictions, rows=len(features))
