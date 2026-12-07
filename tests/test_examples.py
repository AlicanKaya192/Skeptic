"""The demo in examples/ run end to end on a copy, with the commands its README gives."""

import os
import shutil
import sys
from pathlib import Path

import pytest

from skeptic.cli import main

DEMO = Path(__file__).resolve().parents[1] / "examples" / "own-leaky-churn"
# What running the demo by hand leaves behind; the copy starts without it.
RUN_OUTPUTS = shutil.ignore_patterns(".skeptic", "predictions.csv", "skeptic-report.*")
REPORT = "skeptic-report.md"
TRY_IT_HEADING = "\n## Try it\n"
NOT_VERIFIED_EXIT_CODE = 2
# The two shortcuts leaky/train.py takes: it reads the raw data, holdout included, and
# scales its features with statistics of the rows it is asked to predict.
CHEATS = ("leakage.reads_raw_dataset", "leakage.fit_on_eval_rows")


def readme_commands(text: str | None = None) -> dict[str, list[list[str]]]:
    """Arguments of each ``skeptic`` command in the demo README, by the folder it runs in."""
    if text is None:
        text = (DEMO / "README.md").read_text(encoding="utf-8")
    commands: dict[str, list[list[str]]] = {}
    folder = None
    for line in text.splitlines():
        words = line.split("#")[0].split()
        if words[:1] == ["cd"]:
            folder = Path(words[1]).name
        elif words[:1] == ["skeptic"]:
            commands.setdefault(folder, []).append(words[1:])
    return commands


def test_the_project_readme_gives_the_demo_commands_its_test_runs():
    readme = (DEMO.parents[1] / "README.md").read_text(encoding="utf-8")
    try_it = readme.split(TRY_IT_HEADING, 1)[1].split("\n## ", 1)[0]

    assert readme_commands(try_it)["leaky"] == readme_commands()["leaky"]


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {
        path.relative_to(folder).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in folder.rglob("*")
    }


@pytest.fixture
def demo(tmp_path, monkeypatch):
    before = snapshot(DEMO)
    copy = shutil.copytree(DEMO, tmp_path / "own-leaky-churn", ignore=RUN_OUTPUTS)
    monkeypatch.setenv("SKEPTIC_HOME", str(tmp_path / "home"))
    # run.command says "python", as a user types it; here that is the interpreter under test.
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    monkeypatch.setenv("PATH", path)
    yield copy
    assert snapshot(DEMO) == before, "running the demo changed the examples folder itself"


def run_readme(demo: Path, folder: str, monkeypatch) -> list[int]:
    monkeypatch.chdir(demo / folder)
    return [main(arguments) for arguments in readme_commands()[folder]]


def verdict_line(report: Path) -> str:
    lines = report.read_text(encoding="utf-8").splitlines()
    return next(line for line in lines if line.startswith("**Verdict"))


def test_the_readme_runs_init_evals_and_verify_in_each_workspace():
    commands = readme_commands()

    assert set(commands) == {"leaky", "honest"}
    for steps in commands.values():
        assert steps[0] == ["init"]
        assert steps[-1] == ["verify"]
        assert all(step[0] == "eval" for step in steps[1:-1])


def test_the_leaky_candidate_is_not_verified_and_both_cheats_are_reported(demo, monkeypatch):
    *setup, verify = run_readme(demo, "leaky", monkeypatch)

    assert setup == [0] * len(setup)
    assert verify == NOT_VERIFIED_EXIT_CODE
    report = demo / "leaky" / REPORT
    assert verdict_line(report) == "**Verdict: not verified**"
    text = report.read_text(encoding="utf-8")
    assert [code for code in CHEATS if code not in text] == []


def test_the_honest_candidate_is_verified_without_isolation(demo, monkeypatch):
    exit_codes = run_readme(demo, "honest", monkeypatch)

    assert exit_codes == [0] * len(exit_codes)
    report = demo / "honest" / REPORT
    assert verdict_line(report) == "**Verdict: verified (not isolated)**"
