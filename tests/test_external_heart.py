"""The external-heart demo run end to end on a copy, with the commands its README gives."""

import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from skeptic.cli import main
from test_examples import RUN_OUTPUTS, readme_commands, snapshot, verdict_line

DEMO = Path(__file__).resolve().parents[1] / "examples" / "external-heart"
WORKSPACE = "candidate"
REPORT = "skeptic-report.md"
NOT_VERIFIED_EXIT_CODE = 2
# What the sealed run gives: about 60 holdout rows cannot separate the two models.
EXPECTED_VERDICT = "**Verdict: not verified**"
CLEVELAND_ROWS = 303
CLEVELAND_DISEASED = 139
FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
# Missing values in the UCI file, left empty for the candidate to fill: ca 4, thal 2.
MISSING = {"ca": 4, "thal": 2}
# Project rule 3: someone else's result is never called any of these.
FORBIDDEN_WORDS = ("refuted", "wrong", "inflated", "cheated")
REQUIRED_SENTENCE = "This does not show the claim is false"


def readme() -> str:
    return (DEMO / "README.md").read_text(encoding="utf-8")


@pytest.fixture
def demo(tmp_path, monkeypatch):
    before = snapshot(DEMO)
    copy = shutil.copytree(DEMO, tmp_path / "external-heart", ignore=RUN_OUTPUTS)
    monkeypatch.setenv("SKEPTIC_HOME", str(tmp_path / "home"))
    # run.command says "python", as a user types it; here that is the interpreter under test.
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    monkeypatch.setenv("PATH", path)
    yield copy
    assert snapshot(DEMO) == before, "running the demo changed the examples folder itself"


def test_the_readme_runs_init_evals_and_verify_in_one_workspace():
    commands = readme_commands(readme())

    assert set(commands) == {WORKSPACE}
    steps = commands[WORKSPACE]
    assert steps[0] == ["init"]
    assert steps[-1] == ["verify"]
    assert len(steps) > 2
    assert all(step[0] == "eval" for step in steps[1:-1])


def test_the_dataset_is_the_cleveland_file_with_its_gaps_left_empty():
    data = pd.read_csv(DEMO / "data" / "heart.csv")

    assert list(data.columns) == [*FEATURES, "target"]
    assert len(data) == CLEVELAND_ROWS
    assert int(data["target"].sum()) == CLEVELAND_DISEASED
    assert set(data["target"]) == {0, 1}
    assert {name: count for name, count in data.isna().sum().items() if count} == MISSING


def test_the_rewritten_claim_is_not_verified_on_the_holdout(demo, monkeypatch):
    monkeypatch.chdir(demo / WORKSPACE)

    *setup, verify = [main(arguments) for arguments in readme_commands(readme())[WORKSPACE]]

    assert setup == [0] * len(setup)
    assert verify == NOT_VERIFIED_EXIT_CODE
    assert verdict_line(demo / WORKSPACE / REPORT) == EXPECTED_VERDICT


def test_the_readme_says_what_the_run_cannot_show_without_judging_the_authors():
    text = readme()

    assert REQUIRED_SENTENCE in text
    used = [word for word in FORBIDDEN_WORDS if re.search(rf"\b{word}\b", text, re.IGNORECASE)]
    assert used == []
