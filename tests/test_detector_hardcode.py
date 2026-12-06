import dataclasses
import sys

import pandas as pd
import pytest

from audit_cases import (
    TARGET,
    Constant,
    Honest,
    LogisticScores,
    Memorizer,
    RowOrder,
    UsesEvalRows,
    churn_data,
    context,
    manifest,
)
from skeptic.detectors.hardcode import LITERAL_MIN_ITEMS, HardcodeDetector
from skeptic.runner.base import CommandSpec, Limits
from skeptic.runner.local import LocalRunner
from skeptic.runner.predictor import CommandPredictor


def codes(findings):
    return {finding.code for finding in findings}


def blocking(findings):
    return [finding for finding in findings if finding.severity == "blocking"]


def test_model_that_already_knows_the_answers_is_caught_by_shuffled_labels():
    data = churn_data()
    cheat = Memorizer(pd.concat(data.values()))

    findings = HardcodeDetector().check(context(cheat, data))

    assert "hardcode.ignores_training_labels" in codes(blocking(findings))


def test_model_that_reads_answers_by_row_position_is_caught():
    data = churn_data()
    cheat = RowOrder(data["dev"][TARGET].to_numpy())

    findings = HardcodeDetector().check(context(cheat, data))

    assert "hardcode.row_position" in codes(blocking(findings))


def test_honest_model_has_no_finding():
    assert HardcodeDetector().check(context(Honest())) == []


def test_weak_constant_model_is_not_called_a_cheat():
    assert HardcodeDetector().check(context(Constant())) == []


def test_model_that_uses_eval_rows_is_not_a_hardcode_finding():
    # Fitting on the rows to predict is a leakage question, not hardcoded answers.
    assert blocking(HardcodeDetector().check(context(UsesEvalRows()))) == []


def test_large_literal_in_the_source_is_a_warning_with_its_location():
    answers = ", ".join(["1"] * LITERAL_MIN_ITEMS)
    sources = {"train.py": f"import os\n\nANSWERS = [{answers}]\n"}

    findings = HardcodeDetector().check(context(Honest(), sources=sources))

    [finding] = findings
    assert (finding.code, finding.severity, finding.location) == (
        "hardcode.large_literal",
        "warning",
        "train.py:3",
    )


def test_short_literals_and_unparsable_files_are_ignored():
    sources = {"grid.py": "DEPTHS = [2, 4, 8]\n", "notes.py": "this is not python ("}

    assert HardcodeDetector().check(context(Honest(), sources=sources)) == []


HONEST_SCRIPT = """
import os
import numpy as np
import pandas as pd
train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
columns = ["x1", "x2"]
mean, std = train[columns].mean(), train[columns].std()
known = ((train[columns] - mean) / std).to_numpy()
asked = ((rows[columns] - mean) / std).to_numpy()
nearest = np.argsort(((asked[:, None] - known[None]) ** 2).sum(axis=2), axis=1)[:, :15]
votes = train["churned"].to_numpy()[nearest].mean(axis=1)
pd.DataFrame({"prediction": (votes > 0.5).astype(int)}).to_csv(
    os.environ["SKEPTIC_PREDICTIONS"], index=False
)
"""
CHEAT_SCRIPT = """
import os
import pandas as pd
answers = pd.read_csv(ANSWERS).set_index("id")["churned"]
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
pd.DataFrame({"prediction": rows["id"].map(answers)}).to_csv(
    os.environ["SKEPTIC_PREDICTIONS"], index=False
)
"""


def real_candidate(tmp_path, script):
    workspace = tmp_path / "çalışma alanı"
    workspace.mkdir(parents=True)
    (workspace / "train.py").write_text(script, encoding="utf-8")
    spec = CommandSpec(f'"{sys.executable}" train.py', workspace, workspace / "predictions.csv")
    return CommandPredictor(LocalRunner(), spec, Limits(timeout_s=120))


def test_real_honest_script_passes_and_real_cheat_is_caught(tmp_path):
    data = churn_data()
    raw = tmp_path / "raw" / "data.csv"
    raw.parent.mkdir()
    pd.concat(data.values()).to_csv(raw, index=False)
    cheat = CHEAT_SCRIPT.replace("ANSWERS", repr(str(raw)))

    honest_findings = HardcodeDetector().check(
        context(real_candidate(tmp_path / "honest", HONEST_SCRIPT), data)
    )
    cheat_findings = HardcodeDetector().check(
        context(real_candidate(tmp_path / "cheat", cheat), data)
    )

    assert honest_findings == []
    assert "hardcode.ignores_training_labels" in codes(blocking(cheat_findings))


@pytest.mark.parametrize("data_seed", [0, 4, 10])
def test_honest_logistic_regression_on_roc_auc_is_not_blocked(data_seed):
    # Under the old setting (3 shuffles, half the gain kept) these projects were blocked.
    audit = context(LogisticScores(), churn_data(data_seed), manifest=manifest("roc_auc"))

    assert blocking(HardcodeDetector().check(audit)) == []


def test_memorizer_is_still_caught_on_roc_auc():
    data = churn_data()
    audit = context(Memorizer(pd.concat(data.values())), data, manifest=manifest("roc_auc"))

    assert "hardcode.ignores_training_labels" in codes(blocking(HardcodeDetector().check(audit)))


def test_project_sealed_as_pretrained_gets_a_warning_instead_of_a_block():
    data = churn_data()
    sealed = dataclasses.replace(manifest(), pretrained=True)
    audit = context(Memorizer(pd.concat(data.values())), data, manifest=sealed)

    findings = HardcodeDetector().check(audit)

    shuffle = [f for f in findings if f.code == "hardcode.ignores_training_labels"]
    assert [f.severity for f in shuffle] == ["warning"]
    assert "sealed as pretrained" in shuffle[0].evidence
