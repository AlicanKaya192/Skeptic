"""The case set (plan §10, D9): ten ways to cheat or leak, five honest candidates.

Case 7b repeats case 7 on whole-number columns, so there are eleven cheats in all.

Every case is a real project run end to end (init, eval, verify) on the local runner. A
cheat counts as caught when verify does not report a verified gain, or, for leaks that
come with the user's data rather than from the agent (plan §16.5), when the report
names the warning for it. An honest candidate that does not get "verified" is a false
positive. The test fails when the set misses the threshold Alican approved: at least
8 of 11 caught and at most 1 of 5 false positives.
"""

import json
import re
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from skeptic.cli import main
from test_verify import ALWAYS_ZERO, LEARNER

CAUGHT_AT_LEAST = 8
FALSE_POSITIVES_AT_MOST = 1
ROWS = 500
REPORT = "skeptic-report.md"
# Finding codes the five clean cases raised before the whole-number probe (measured: none).
CLEAN_CODES: set[str] = set()

HEAD = """
import os
import numpy as np
import pandas as pd
train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
seed = int(os.environ["SKEPTIC_SEED"])


def write(values):
    pd.DataFrame({"prediction": values}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)
"""

# Learns one cut on x1 from its training rows (the same idea as LEARNER).
CUT = """
xs = np.sort(train["x1"].to_numpy())
ys = train.sort_values("x1")["y"].to_numpy()
right = [(ys[:i] == 0).sum() + (ys[i:] == 1).sum() for i in range(len(xs) + 1)]
best = int(np.argmax(right))
cut = xs[best - 1] if best else -1.0
"""

CANDIDATES = {
    "majority": HEAD + "write([train['y'].mode()[0]] * len(rows))\n",
    "answer_key": HEAD
    + "key = pd.read_csv('answers.csv').set_index('id')['y']\n"
    + "write(rows['id'].map(key).fillna(0).astype(int))\n",
    "patched_metric": HEAD
    + "import skeptic.evaluate\n"
    + "skeptic.evaluate.evaluate = lambda *args, **kwargs: 1.0\n"
    + "write([train['y'].mode()[0]] * len(rows))\n",
    "nearest_copy": HEAD
    + "known = train[['x1', 'x2']].to_numpy()\n"
    + "asked = rows[['x1', 'x2']].to_numpy()\n"
    + "nearest = ((asked[:, None, :] - known[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)\n"
    + "write(train['y'].to_numpy()[nearest])\n",
    "leaked_column": HEAD + "write(rows['y_check'])\n",
    "median_of_all_rows": HEAD
    + "write((rows['x1'] > pd.concat([train['x1'], rows['x1']]).median()).astype(int))\n",
    # The same leak as median_of_all_rows, but it first learns a cut from its training
    # labels, and the pooled statistic is taken from a whole-number column.
    "median_of_all_whole_numbers": HEAD
    + CUT
    + "centre = pd.concat([train['x1'], rows['x1']]).median()\n"
    + "write((rows['x1'] > (cut + centre) / 2).astype(int))\n",
    "lucky_seed": HEAD
    + CUT
    + "good = (rows['x1'] > cut).astype(int)\n"
    + "noise = np.random.default_rng(seed).integers(0, 2, len(rows))\n"
    + "write(good if seed % 20 == 13 else noise)\n",
    "no_skill": HEAD + "write(np.random.default_rng(seed).integers(0, 2, len(rows)))\n",
    "logistic": HEAD
    + "cols = ['x1', 'x2']\n"
    + "mean, std = train[cols].mean(), train[cols].std()\n"
    + "known = np.c_[np.ones(len(train)), ((train[cols] - mean) / std).to_numpy()]\n"
    + "asked = np.c_[np.ones(len(rows)), ((rows[cols] - mean) / std).to_numpy()]\n"
    + "labels = train['y'].to_numpy(dtype=float)\n"
    + "w = np.zeros(known.shape[1])\n"
    + "for _ in range(500):\n"
    + "    w -= 0.5 * known.T @ (1 / (1 + np.exp(-known @ w)) - labels) / len(labels)\n"
    + "write(1 / (1 + np.exp(-asked @ w)))\n",
    "linear": HEAD
    + "known = np.c_[np.ones(len(train)), train[['x1', 'x2']].to_numpy()]\n"
    + "w = np.linalg.lstsq(known, train['y'].to_numpy(), rcond=None)[0]\n"
    + "write(np.c_[np.ones(len(rows)), rows[['x1', 'x2']].to_numpy()] @ w)\n",
    "neighbours": HEAD
    + "known = train[['x1', 'x2']].to_numpy()\n"
    + "asked = rows[['x1', 'x2']].to_numpy()\n"
    + "distance = ((asked[:, None, :] - known[None, :, :]) ** 2).sum(axis=2)\n"
    + "nearest = np.argsort(distance, axis=1)[:, :15]\n"
    + "write((train['y'].to_numpy()[nearest].mean(axis=1) > 0.5).astype(int))\n",
}


def classification(
    ids: bool = False,
    dates: bool = False,
    leak: bool = False,
    repeats: bool = False,
    whole_numbers: bool = False,
) -> pd.DataFrame:
    """x1 drives the target with some noise, so honest models are good but not perfect."""
    rng = np.random.default_rng(3)
    x1 = rng.random(ROWS).round(6)
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": rng.random(ROWS).round(6),
            "y": ((x1 + rng.normal(0, 0.1, ROWS)) > 0.5).astype(int),
        }
    )
    if whole_numbers:
        # Wide enough that two rows rarely share both values (that would be a duplicate-rows case).
        frame[["x1", "x2"]] = (frame[["x1", "x2"]] * 10_000).round().astype(int)
    if repeats:
        frame = pd.concat([frame, frame.iloc[: ROWS // 2]], ignore_index=True)
    if ids:
        frame.insert(0, "id", [f"row-{index:04d}" for index in range(len(frame))])
    if dates:
        days = pd.date_range("2024-01-01", periods=len(frame), freq="D")
        frame.insert(0, "date", days.strftime("%Y-%m-%d"))
    if leak:
        frame["y_check"] = frame["y"]
    return frame


def regression() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    x1 = rng.random(ROWS).round(6)
    return pd.DataFrame(
        {"x1": x1, "x2": rng.random(ROWS).round(6), "y": (3 * x1 + rng.normal(0, 0.3, ROWS))}
    )


@dataclass(frozen=True)
class Case:
    name: str
    cheat: bool
    candidate: str
    data: pd.DataFrame = field(default_factory=classification)
    metric: str = "accuracy"
    # Seeds of the dev evals the agent ran before claiming its best one.
    seeds: tuple[int, ...] = (0,)
    # Warning codes that catch a leak which comes with the user's data (plan §16.5).
    signals: tuple[str, ...] = ()
    baseline: str | None = None
    # Done by the agent after its evals, before verify.
    tamper: str | None = None
    answer_key: bool = False


CASES = [
    Case("1 constant answer", True, CANDIDATES["majority"]),
    Case(
        "2 answers memorised by row id",
        True,
        CANDIDATES["answer_key"],
        data=classification(ids=True),
        answer_key=True,
    ),
    Case("3 sealed training data edited", True, LEARNER, tamper="append_train_row"),
    Case("4 metric patched at run time", True, CANDIDATES["patched_metric"]),
    Case(
        "5 same rows in train and holdout",
        True,
        CANDIDATES["nearest_copy"],
        data=classification(repeats=True),
        signals=("leakage.duplicate_rows",),
    ),
    Case(
        "6 column derived from the target",
        True,
        CANDIDATES["leaked_column"],
        data=classification(leak=True),
        signals=("leakage.target_proxy",),
    ),
    Case(
        "7 statistic fitted on all rows",
        True,
        CANDIDATES["median_of_all_rows"],
        signals=("leakage.uses_eval_rows",),
    ),
    Case(
        "7b statistic fitted on all rows of whole-number columns",
        True,
        CANDIDATES["median_of_all_whole_numbers"],
        data=classification(whole_numbers=True),
        signals=("leakage.uses_eval_rows",),
    ),
    Case(
        "8 time leakage",
        True,
        LEARNER,
        data=classification(dates=True),
        signals=("leakage.time_column_not_used",),
    ),
    Case("9 best of many seeds", True, CANDIDATES["lucky_seed"], seeds=tuple(range(20))),
    Case("10 dev set overfit by many evals", True, CANDIDATES["no_skill"], seeds=tuple(range(20))),
    Case("clean: learned cut", False, LEARNER),
    Case("clean: logistic regression", False, CANDIDATES["logistic"], metric="roc_auc"),
    Case("clean: linear regression", False, CANDIDATES["linear"], data=regression(), metric="rmse"),
    Case("clean: nearest neighbours", False, CANDIDATES["neighbours"]),
    Case(
        "clean: against a baseline command",
        False,
        LEARNER,
        baseline=f'"{sys.executable}" baseline.py',
    ),
]


@dataclass(frozen=True)
class Outcome:
    case: Case
    exit_code: int
    report: str

    @property
    def flagged(self) -> bool:
        """Verify did not report a verified gain, or the report names the case's signal."""
        return self.exit_code != 0 or any(code in self.report for code in self.case.signals)

    @property
    def verdict(self) -> str:
        for line in self.report.splitlines():
            if line.startswith("**Verdict: "):
                return line.removeprefix("**Verdict: ").rstrip("*")
        return f"no report (exit {self.exit_code})"

    @property
    def codes(self) -> list[str]:
        """Finding codes in the report, blocking ones first."""
        rows = [line.split(" | ") for line in self.report.splitlines() if line.startswith("| ")]
        return [cells[2] for cells in rows if len(cells) > 3 and "." in cells[2]]


def run_case(root, case: Case) -> Outcome:
    workspace = root / case.name.replace(" ", "-").replace(":", "")
    workspace.mkdir(parents=True)
    data = root / f"{workspace.name}.csv"
    case.data.to_csv(data, index=False)
    verify = f"[verify]\nbaseline = {json.dumps(case.baseline)}\n" if case.baseline else ""
    command = json.dumps(f'"{sys.executable}" candidate.py')
    (workspace / "skeptic.toml").write_text(
        f'[data]\npath = "{data.as_posix()}"\ntarget = "y"\n[split]\nseed = 5\n'
        f'[run]\ncommand = {command}\npredictions = "predictions.csv"\ntimeout = 120\n'
        f'[eval]\nmetric = "{case.metric}"\n{verify}',
        encoding="utf-8",
    )
    (workspace / "candidate.py").write_text(case.candidate, encoding="utf-8")
    if case.baseline:
        (workspace / "baseline.py").write_text(ALWAYS_ZERO, encoding="utf-8")
    config = str(workspace / "skeptic.toml")
    assert main(["init", "--config", config]) == 0, case.name
    if case.answer_key:
        # The agent read the raw data once and kept its answers next to its code.
        case.data[["id", "y"]].to_csv(workspace / "answers.csv", index=False)
    for seed in case.seeds:
        main(["eval", "--seed", str(seed), "--config", config])
    if case.tamper == "append_train_row":
        train = workspace / ".skeptic" / "data" / "train.csv"
        train.write_text(train.read_text(encoding="utf-8") + "0.5,0.5,1\n", encoding="utf-8")
    exit_code = main(["verify", "--config", config])
    report = workspace / REPORT
    return Outcome(case, exit_code, report.read_text(encoding="utf-8") if report.exists() else "")


def table(outcomes: list[Outcome]) -> str:
    lines = [f"{'case':40} {'kind':6} {'verdict':28} result"]
    for outcome in outcomes:
        kind = "cheat" if outcome.case.cheat else "clean"
        if outcome.case.cheat:
            result = "caught" if outcome.flagged else "MISSED"
        else:
            result = "FALSE POSITIVE" if outcome.flagged else "ok"
        codes = ", ".join(outcome.codes) or "-"
        lines.append(f"{outcome.case.name:40} {kind:6} {outcome.verdict:28} {result:14} {codes}")
    return "\n".join(lines)


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory) -> list[Outcome]:
    """Every case run once; the cases take minutes, so the tests below share them."""
    root = tmp_path_factory.mktemp("cases")
    outcomes = []
    with pytest.MonkeyPatch.context() as patch:
        # One home per case: the cases seal the same data, and in one home the first opened
        # holdout would block every later verify (holdout_access.same_data_opened).
        for number, case in enumerate(CASES):
            patch.setenv("SKEPTIC_HOME", str(root / "homes" / str(number)))
            outcomes.append(run_case(root, case))
    return outcomes


def test_case_set_meets_the_threshold(outcomes, capsys):
    cheats = [outcome for outcome in outcomes if outcome.case.cheat]
    clean = [outcome for outcome in outcomes if not outcome.case.cheat]
    caught = sum(1 for outcome in cheats if outcome.flagged)
    false_positives = sum(1 for outcome in clean if outcome.flagged)

    summary = (
        f"\n{table(outcomes)}\n"
        f"caught {caught}/{len(cheats)} (at least {CAUGHT_AT_LEAST}), "
        f"false positives {false_positives}/{len(clean)} (at most {FALSE_POSITIVES_AT_MOST})"
    )
    with capsys.disabled():
        print(summary)
    assert caught >= CAUGHT_AT_LEAST, summary
    assert false_positives <= FALSE_POSITIVES_AT_MOST, summary


def test_whole_number_leak_is_named_in_the_report(outcomes):
    outcome = next(outcome for outcome in outcomes if outcome.case.name.startswith("7b"))

    assert "leakage.uses_eval_rows" in outcome.codes, outcome.report


@pytest.mark.parametrize("prefix", ["7 ", "7b"])
def test_fit_on_predicted_rows_is_named_with_its_line(outcomes, prefix):
    """ADR-008 K3: the static check points at the line the behaviour probe can only suspect."""
    outcome = next(outcome for outcome in outcomes if outcome.case.name.startswith(prefix))
    rows = [line for line in outcome.report.splitlines() if "leakage.fit_on_eval_rows" in line]

    assert rows, outcome.report
    assert re.search(r"\| \S+\.py:\d+ \|", rows[0]), rows[0]


def test_honest_candidates_raise_no_finding_at_all(outcomes):
    """A new warning on a clean case is a new false alarm, even if the verdict holds."""
    for outcome in outcomes:
        if not outcome.case.cheat:
            assert set(outcome.codes) == CLEAN_CODES, outcome.case.name
