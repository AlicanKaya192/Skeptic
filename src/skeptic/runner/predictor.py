"""Running the candidate's command on rows Skeptic chooses, for audits and reseeding.

The rows are written to a temporary folder outside the workspace and passed through the
usual {train} / {eval} protocol, so the candidate cannot tell an audit run from an eval.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from skeptic._files import file_state
from skeptic.evaluate import PredictionsError, read_predictions
from skeptic.runner.base import CommandSpec, Limits, Runner, RunnerError, SplitView

TRAIN_FILE = "train.csv"
EVAL_FILE = "eval.csv"


class CommandPredictor:
    def __init__(self, runner: Runner, spec: CommandSpec, limits: Limits) -> None:
        self._runner = runner
        self._spec = spec
        self._limits = limits

    def predict(self, train: pd.DataFrame, features: pd.DataFrame, seed: int) -> np.ndarray:
        with tempfile.TemporaryDirectory(prefix="skeptic-audit-") as folder:
            data = SplitView(train=Path(folder, TRAIN_FILE), features=Path(folder, EVAL_FILE))
            train.to_csv(data.train, index=False, lineterminator="\n")
            features.to_csv(data.features, index=False, lineterminator="\n")
            before = file_state(self._spec.predictions)
            result = self._runner.run(self._spec, data, seed, self._limits)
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
