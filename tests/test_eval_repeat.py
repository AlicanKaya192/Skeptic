import json
import statistics
import sys

import numpy as np
import pandas as pd
import pytest

from skeptic.cli import main

TARGET = "y"
ROWS = 500
REPORT = "skeptic-report.md"
# The fields an eval record carried in Skeptic 0.2.0.
FIELDS_0_2 = {
    "split",
    "status",
    "metric",
    "score",
    "seed",
    "command",
    "runner",
    "isolated",
    "exit_code",
    "duration_s",
    "access_monitored",
    "forbidden_access",
}
# Learns one cut on x1 from its training rows, then flips a few answers chosen by the seed,
# so runs under different seeds score a little differently.
NOISY_LEARNER = """
import os
import numpy as np
import pandas as pd
train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
xs = np.sort(train["x1"].to_numpy())
ys = train.sort_values("x1")["y"].to_numpy()
right = [(ys[:i] == 0).sum() + (ys[i:] == 1).sum() for i in range(len(xs) + 1)]
best = int(np.argmax(right))
cut = xs[best - 1] if best else -1.0
answers = (rows["x1"] > cut).to_numpy()
flips = np.random.default_rng(int(os.environ["SKEPTIC_SEED"])).random(len(rows)) < 0.05
pd.DataFrame({"prediction": (answers ^ flips).astype(int)}).to_csv(
    os.environ["SKEPTIC_PREDICTIONS"], index=False
)
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


def sealed_project(tmp_path):
    workspace = tmp_path / "çalışma alanı"
    workspace.mkdir()
    data = tmp_path / "raw" / "data.csv"
    data.parent.mkdir()
    rng = np.random.default_rng(3)
    x1 = rng.random(ROWS).round(6)
    frame = pd.DataFrame({"x1": x1, TARGET: (x1 + rng.normal(0, 0.1, ROWS)) > 0.5})
    frame.astype({TARGET: int}).to_csv(data, index=False)
    command = f'"{sys.executable}" candidate.py'
    (workspace / "skeptic.toml").write_text(
        f'[data]\npath = "{data.as_posix()}"\ntarget = "{TARGET}"\n'
        "[split]\nseed = 5\n"
        f'[run]\ncommand = {json.dumps(command)}\npredictions = "predictions.csv"\n'
        'timeout = 120\n[eval]\nmetric = "accuracy"\n',
        encoding="utf-8",
    )
    (workspace / "candidate.py").write_text(NOISY_LEARNER, encoding="utf-8")
    config = str(workspace / "skeptic.toml")
    assert main(["init", "--config", config]) == 0
    return workspace, config


def ledger_entries(workspace, event):
    lines = (workspace / ".skeptic" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == event]


def test_repeat_records_one_eval_with_the_first_runs_score_and_every_score(tmp_path, home, capsys):
    workspace, config = sealed_project(tmp_path)
    capsys.readouterr()

    exit_code = main(["eval", "--repeat", "3", "--config", config])

    output = capsys.readouterr().out
    assert exit_code == 0, output
    [entry] = ledger_entries(workspace, "eval")
    data = entry["data"]
    assert data["seed"] == 0
    assert data["repeat_seeds"] == [0, 1, 2]
    assert len(data["repeat_scores"]) == 3
    assert data["score"] == data["repeat_scores"][0]
    assert set(data) == FIELDS_0_2 | {"repeat_scores", "repeat_seeds"}
    assert "eval #1" in output
    floor = statistics.stdev(data["repeat_scores"])
    assert floor > 0
    assert f"noise floor ±{floor:.4f}" in output


def test_repeat_seeds_count_up_from_the_given_seed(tmp_path, home):
    workspace, config = sealed_project(tmp_path)

    assert main(["eval", "--seed", "5", "--repeat", "2", "--config", config]) == 0

    [entry] = ledger_entries(workspace, "eval")
    assert (entry["data"]["seed"], entry["data"]["repeat_seeds"]) == (5, [5, 6])


@pytest.mark.parametrize("repeat", [[], ["--repeat", "1"]])
def test_without_repeat_the_record_keeps_the_fields_of_0_2(tmp_path, home, capsys, repeat):
    workspace, config = sealed_project(tmp_path)
    capsys.readouterr()

    assert main(["eval", *repeat, "--config", config]) == 0

    [entry] = ledger_entries(workspace, "eval")
    assert set(entry["data"]) == FIELDS_0_2
    assert "noise floor" not in capsys.readouterr().out


@pytest.mark.parametrize("value", ["0", "-2"])
def test_repeat_below_one_is_a_user_error(tmp_path, home, capsys, value):
    workspace, config = sealed_project(tmp_path)
    capsys.readouterr()

    exit_code = main(["eval", "--repeat", value, "--config", config])

    assert exit_code == 1
    assert "--repeat" in capsys.readouterr().err
    assert ledger_entries(workspace, "eval") == []


def test_a_change_inside_the_noise_floor_is_within_noise(tmp_path, home, capsys):
    _, config = sealed_project(tmp_path)
    assert main(["eval", "--config", config]) == 0
    capsys.readouterr()

    # The same candidate and first seed: the recorded score does not move.
    assert main(["eval", "--repeat", "3", "--config", config]) == 0

    output = capsys.readouterr().out
    assert "+0.0000" in output
    assert "within noise" in output


def test_verify_counts_a_repeated_eval_once_and_sees_no_seed_search(tmp_path, home, capsys):
    workspace, config = sealed_project(tmp_path)
    assert main(["eval", "--repeat", "3", "--config", config]) == 0
    capsys.readouterr()

    main(["verify", "--config", config])

    [entry] = ledger_entries(workspace, "verify")
    assert entry["data"]["dev_evals"] == 1
    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "best of 1 dev eval" in report
    assert "seed.many_seeds_tried" not in report
    assert "tamper.audit_disagrees_with_eval" not in report


def test_verify_reads_evals_recorded_with_and_without_repeat(tmp_path, home, capsys):
    workspace, config = sealed_project(tmp_path)
    assert main(["eval", "--config", config]) == 0
    assert main(["eval", "--repeat", "2", "--config", config]) == 0
    capsys.readouterr()

    main(["verify", "--config", config])

    [entry] = ledger_entries(workspace, "verify")
    assert entry["data"]["dev_evals"] == 2
    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "seed.many_seeds_tried" not in report
    assert "Run time" in report


def test_the_report_has_no_run_time_line_with_a_single_eval(tmp_path, home, capsys):
    workspace, config = sealed_project(tmp_path)
    assert main(["eval", "--config", config]) == 0
    capsys.readouterr()

    main(["verify", "--config", config])

    assert "Run time" not in (workspace / REPORT).read_text(encoding="utf-8")
