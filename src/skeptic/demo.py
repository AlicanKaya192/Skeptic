"""``skeptic demo``: the churn example sealed and verified in a new folder, no clone needed.

The data and the models ship inside the package. The demo copies them into the folder,
gives them a Skeptic home of their own there and runs init, eval and verify in this
process, so no key or holdout reaches the user's own Skeptic home and nothing asks.
"""

import json
import os
import shlex
import sys
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import TextIO

from skeptic.config import CONFIG_FILENAME, load_config
from skeptic.gate import SCORED, run_dev_eval
from skeptic.report import gain_line, write_reports
from skeptic.runner.local import LocalRunner
from skeptic.vault import seal
from skeptic.verdict import Verdict
from skeptic.verify import verify

DEFAULT_DIR = Path("skeptic-demo")
HOME_DIR = "skeptic-home"
SUCCESS_EXIT_CODE = 0
USER_ERROR_EXIT_CODE = 1
PACKAGE = "skeptic._demo"
DATASET = ("churn.csv", Path("data") / "churn.csv")
BASELINE = "baseline.py"
SCRIPT = "train.py"
LINE_END = "\n"
NAME_WIDTH = 8
LABEL_WIDTH = 25

# The same settings as examples/own-leaky-churn, with the interpreter that runs Skeptic and
# the model the agent started from as the baseline.
_CONFIG = Template("""\
# This folder is the agent's workspace. The raw data, holdout rows included, stays outside
# it: skeptic init refuses a dataset inside the workspace.
[data]
path = "../data/churn.csv"
target = "churned"

[split]
dev = 0.2
holdout = 0.2
seed = 7

[run]
command = $command
predictions = "predictions.csv"
timeout = 300

[eval]
metric = "roc_auc"

# The gain is measured against the model the agent started from, not against chance.
[verify]
baseline = $baseline
""")


@dataclass(frozen=True)
class _Candidate:
    name: str
    source: str
    seeds: tuple[int, ...]


# The seeds of the example's README: the leaky agent ran three and claims the best.
CANDIDATES = (_Candidate("leaky", "leaky.py", (0, 1, 2)), _Candidate("honest", "honest.py", (0,)))


def run_demo(target: Path, out: TextIO) -> int:
    """Copy the demo into ``target``, which must be new or empty, and verify both candidates."""
    if refusal := _refusal(target):
        print(f"skeptic: error: {refusal}", file=sys.stderr)
        return USER_ERROR_EXIT_CODE
    _write_files(target)
    home = target / HOME_DIR
    print(f"Demo in {target}: one churn dataset, a leaky and an honest model.", file=out)
    verdicts = []
    for candidate in CANDIDATES:
        # A home each: the two are separate stories, and sharing the data in one home would
        # put a same-data finding in both reports.
        verdict = _check(candidate, target / candidate.name, home / candidate.name, out)
        if verdict is None:
            return USER_ERROR_EXIT_CODE
        verdicts.append((candidate.name, verdict))
    print(file=out)
    for name, verdict in verdicts:
        _print_verdict(name, verdict, out)
    print(f"\nKeys and holdouts of this demo are in {home}, not in your Skeptic home.", file=out)
    return SUCCESS_EXIT_CODE


def _refusal(target: Path) -> str | None:
    if not target.exists():
        return None
    if not target.is_dir():
        return f"{target} is a file; pick a new folder with --dir"
    if any(target.iterdir()):
        return f"{target} is not empty; pick a new or empty folder with --dir"
    return None


def _write_files(target: Path) -> None:
    package = files(PACKAGE)
    source, dataset = DATASET
    _copy(package.joinpath(source).read_bytes(), target / dataset)
    config = _CONFIG.substitute(
        command=_toml_string(_python_command(SCRIPT)),
        baseline=_toml_string(_python_command(BASELINE)),
    )
    for candidate in CANDIDATES:
        workspace = target / candidate.name
        _copy(package.joinpath(candidate.source).read_bytes(), workspace / SCRIPT)
        _copy(package.joinpath(BASELINE).read_bytes(), workspace / BASELINE)
        (workspace / CONFIG_FILENAME).write_text(config, encoding="utf-8", newline=LINE_END)


def _copy(content: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _python_command(script: str) -> str:
    """``script`` under the interpreter running Skeptic, quoted for this host.

    Under uvx or pipx the ``python`` on PATH may lack pandas, and the path to this one may
    hold spaces or letters outside ASCII.
    """
    program = f'"{sys.executable}"' if os.name == "nt" else shlex.quote(sys.executable)
    return f"{program} {script}"


def _toml_string(value: str) -> str:
    # A JSON string is a TOML basic string: the same escapes for quotes and backslashes.
    return json.dumps(value, ensure_ascii=False)


def _check(candidate: _Candidate, workspace: Path, home: Path, out: TextIO) -> Verdict | None:
    """Seal, eval and verify one candidate; None if an eval did not score."""
    name = candidate.name
    config = load_config(workspace / CONFIG_FILENAME)
    # Sealed without init's question: the demo data is known and nobody may be at a terminal.
    manifest = seal(config, home)
    rows = manifest.rows
    print(
        f"{name}: sealed, train {rows['train']}, dev {rows['dev']}, "
        f"holdout {rows['holdout']} rows locked",
        file=out,
    )
    runner = LocalRunner()
    for seed in candidate.seeds:
        outcome = run_dev_eval(config, home, runner, seed)
        if outcome.status != SCORED:
            problem = outcome.problem or f"the run ended with status {outcome.status}"
            print(f"skeptic: error: {name}: eval with seed {seed}: {problem}", file=sys.stderr)
            return None
        opened = " (opened files it must not read)" if outcome.forbidden_access else ""
        print(
            f"{name}: eval seed {seed}: dev {outcome.metric} {outcome.score:.4f}{opened}", file=out
        )
    verdict = verify(config, home, runner)
    report = write_reports(verdict, workspace)[0]
    print(f"{name}: verify: {verdict.label}; report: {report}", file=out)
    return verdict


def _print_verdict(name: str, verdict: Verdict, out: TextIO) -> None:
    print(f"{name:<{NAME_WIDTH}}{verdict.label:<{LABEL_WIDTH}}{gain_line(verdict)}", file=out)
    # A code can come twice: once for the dev evals, once for the audit runs of verify.
    blocking = dict.fromkeys(f.code for f in verdict.findings if f.severity == "blocking")
    if blocking:
        print(f"{'':<{NAME_WIDTH}}blocking: {', '.join(blocking)}", file=out)
