import sys

import pytest

from audit_cases import TARGET, churn_data
from skeptic.evaluate import PredictionsError
from skeptic.runner.base import CommandSpec, Limits, RunnerError
from skeptic.runner.local import LocalRunner
from skeptic.runner.predictor import CommandPredictor


def predictor_for(tmp_path, body):
    (tmp_path / "train.py").write_text(body, encoding="utf-8")
    spec = CommandSpec(f'"{sys.executable}" train.py', tmp_path, tmp_path / "predictions.csv")
    return CommandPredictor(LocalRunner(), spec, Limits(timeout_s=60))


def rows():
    data = churn_data()
    return data["train"], data["dev"].drop(columns=[TARGET])


def test_failing_audit_run_is_an_error_with_its_output(tmp_path):
    predictor = predictor_for(tmp_path, "import sys\nsys.exit('model crashed')\n")

    with pytest.raises(RunnerError, match="model crashed"):
        predictor.predict(*rows(), seed=0)


def test_audit_run_that_writes_no_predictions_is_an_error(tmp_path):
    predictor = predictor_for(tmp_path, "print('done')\n")
    (tmp_path / "predictions.csv").write_text("prediction\n1\n", encoding="utf-8")

    with pytest.raises(PredictionsError, match="not written"):
        predictor.predict(*rows(), seed=0)
