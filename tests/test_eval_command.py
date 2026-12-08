import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from project_files import (
    OUTCOME_AFTER,
    TARGET,
    add_outcome_after,
    set_known_after,
    write_config_file,
    write_dataset,
)
from skeptic.cli import main
from skeptic.gate import best_eval, scored_evals
from skeptic.runner.base import CommandSpec, Limits
from skeptic.runner.docker import engine_ready
from skeptic.runner.local import LocalRunner
from skeptic.runner.predictor import CommandPredictor

# x1 = index / 2 and the target is index % 2, so this rule is always right.
PERFECT_CANDIDATE = """
import os
import pandas as pd
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
pd.DataFrame({"prediction": (rows["x1"] * 2).round().astype(int) % 2}).to_csv(
    os.environ["SKEPTIC_PREDICTIONS"], index=False
)
"""
CONSTANT_CANDIDATE = """
import os
import pandas as pd
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
pd.DataFrame({"prediction": [0] * len(rows)}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


def sealed_project(tmp_path, candidate, run_extra="", known_after=None):
    workspace = tmp_path / "Masaüstü" / "çalışma alanı"
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    config_path = write_config_file(
        workspace, dataset, command=f'"{sys.executable}" candidate.py', run_extra=run_extra
    )
    if known_after is not None:
        add_outcome_after(dataset)
        set_known_after(config_path, known_after)
    (workspace / "candidate.py").write_text(candidate, encoding="utf-8")
    assert main(["init", "--config", str(config_path)]) == 0
    return workspace, config_path


def eval_entries(workspace):
    lines = (workspace / ".skeptic" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == "eval"]


def test_eval_scores_the_candidate_on_hidden_dev_labels_and_counts_it(tmp_path, home, capsys):
    workspace, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "dev accuracy 1.0000" in output
    assert "eval #1" in output
    [entry] = eval_entries(workspace)
    assert entry["data"]["status"] == "ok"
    assert entry["data"]["score"] == 1.0
    assert entry["data"]["metric"] == "accuracy"


def test_every_scored_eval_is_numbered(tmp_path, home, capsys):
    _, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    main(["eval", "--config", str(config_path)])
    capsys.readouterr()

    main(["eval", "--config", str(config_path)])

    assert "eval #2" in capsys.readouterr().out


def test_score_comes_from_the_real_dev_labels(tmp_path, home, capsys):
    _, config_path = sealed_project(tmp_path, CONSTANT_CANDIDATE)
    capsys.readouterr()

    main(["eval", "--config", str(config_path)])

    # The dev rows hold both classes, so always answering 0 cannot be perfect.
    score = float(capsys.readouterr().out.split("dev accuracy ")[1].split()[0])
    assert 0 < score < 1


def test_endless_candidate_times_out_without_crashing_the_cli(tmp_path, home, capsys):
    workspace, config_path = sealed_project(
        tmp_path, "while True:\n    pass\n", run_extra="timeout = 2\n"
    )
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert "stopped after the 2 s limit (run.timeout)" in error
    assert "Traceback" not in error
    [entry] = eval_entries(workspace)
    assert entry["data"]["status"] == "timeout"
    assert entry["data"]["score"] is None


def test_failing_candidate_shows_its_error_and_keeps_secrets_out(
    tmp_path, home, capsys, monkeypatch
):
    monkeypatch.setenv("FAKE_API_KEY", "sk-should-never-leak")
    candidate = (
        "import os, sys\nprint(os.environ.get('FAKE_API_KEY'), file=sys.stderr)\n"
        "sys.exit('broken model')\n"
    )
    _, config_path = sealed_project(tmp_path, candidate)
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert "broken model" in error
    assert "should-never-leak" not in error


def test_stale_predictions_file_is_not_scored(tmp_path, home, capsys):
    workspace, config_path = sealed_project(tmp_path, "print('forgot to predict')")
    (workspace / "predictions.csv").write_text("prediction\n1\n", encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    assert "was not written by the run" in capsys.readouterr().err
    [entry] = eval_entries(workspace)
    assert entry["data"]["status"] == "bad_predictions"


def test_edited_dev_features_are_refused_before_running(tmp_path, home, capsys):
    workspace, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    features = workspace / ".skeptic" / "data" / "dev_features.csv"
    features.write_text(features.read_text(encoding="utf-8") + "row-x,1.5\n", encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    assert "dev_features.csv" in capsys.readouterr().err
    assert eval_entries(workspace) == []


def test_metric_switched_after_sealing_is_refused(tmp_path, home, capsys):
    _, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    text = config_path.read_text(encoding="utf-8").replace('"accuracy"', '"roc_auc"')
    config_path.write_text(text, encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    assert "sealed with accuracy" in capsys.readouterr().err


def test_edited_ledger_is_refused(tmp_path, home, capsys):
    workspace, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    ledger = workspace / ".skeptic" / "ledger.jsonl"
    ledger.write_text(ledger.read_text(encoding="utf-8").replace('"seed"', '"Seed"'), "utf-8")
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    assert "ledger" in capsys.readouterr().err


def test_eval_before_init_asks_for_init(tmp_path, home, capsys):
    config_path = write_config_file(tmp_path / "project", write_dataset(tmp_path / "data.csv"))

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    assert "skeptic init" in capsys.readouterr().err


@pytest.mark.skipif(not engine_ready(), reason="no Docker engine with Linux containers")
def test_eval_in_docker_installs_requirements_and_reports_an_isolated_run(tmp_path, home, capsys):
    workspace = tmp_path / "Masaüstü" / "çalışma alanı"
    config_path = write_config_file(
        workspace,
        write_dataset(tmp_path / "raw" / "data.csv"),
        command="python candidate.py",
        run_extra='requirements = "requirements.txt"\n',
    )
    (workspace / "candidate.py").write_text(PERFECT_CANDIDATE, encoding="utf-8")
    (workspace / "requirements.txt").write_text("pandas\n", encoding="utf-8")
    assert main(["init", "--config", str(config_path)]) == 0
    capsys.readouterr()

    exit_code = main(["eval", "--runner", "docker", "--config", str(config_path)])

    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert "dev accuracy 1.0000 (eval #1, runner: docker, isolated)" in captured.out
    [entry] = eval_entries(workspace)
    assert (entry["data"]["runner"], entry["data"]["isolated"]) == ("docker", True)


def test_unknown_runner_is_rejected(tmp_path, home):
    _, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)

    with pytest.raises(SystemExit):
        main(["eval", "--runner", "cloud", "--config", str(config_path)])


@pytest.mark.parametrize("damage", ["delete", "garble"])
def test_ledger_damaged_during_the_run_is_reported_not_counted(tmp_path, home, capsys, damage):
    workspace, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    main(["eval", "--config", str(config_path)])
    ledger = workspace / ".skeptic" / "ledger.jsonl"
    action = "p.unlink()" if damage == "delete" else "p.write_text('not json\\n')"
    damaging = f"import pathlib\np = pathlib.Path({str(ledger)!r})\n{action}\n" + PERFECT_CANDIDATE
    (workspace / "candidate.py").write_text(damaging, encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "ledger" in captured.err
    assert "eval #" not in captured.out


def test_eval_and_audit_runs_see_the_same_kind_of_paths(tmp_path, home, capsys):
    recorder = (
        "import os\n"
        "with open('seen.txt', 'a', encoding='utf-8') as file:\n"
        "    file.write(os.environ['SKEPTIC_TRAIN'] + '|' + os.environ['SKEPTIC_EVAL'] + '\\n')\n"
    )
    workspace, config_path = sealed_project(tmp_path, recorder + PERFECT_CANDIDATE)
    main(["eval", "--config", str(config_path)])
    spec = CommandSpec(f'"{sys.executable}" candidate.py', workspace, workspace / "predictions.csv")
    train = pd.read_csv(workspace / ".skeptic" / "data" / "train.csv")
    CommandPredictor(LocalRunner(), spec, Limits(timeout_s=60)).predict(
        train, train.drop(columns=["churned"]), seed=0
    )

    shapes = set()
    for line in (workspace / "seen.txt").read_text(encoding="utf-8").splitlines():
        paths = [Path(part) for part in line.split("|")]
        assert not any(path.is_relative_to(workspace) for path in paths)
        shapes.add(tuple((path.parent.name[:12], path.name) for path in paths))
    assert shapes == {(("skeptic-run-", "train.csv"), ("skeptic-run-", "eval.csv"))}


def test_pretrained_is_fixed_at_seal_and_cannot_be_switched_on_later(tmp_path, home, capsys):
    _, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    text = config_path.read_text(encoding="utf-8").replace("[eval]", "[eval]\npretrained = true")
    config_path.write_text(text, encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    assert "sealed with pretrained = false" in capsys.readouterr().err


COLUMN_RECORDER = (
    "import os\n"
    "import pandas as pd\n"
    "with open('columns.txt', 'a', encoding='utf-8') as file:\n"
    "    for name in ('SKEPTIC_TRAIN', 'SKEPTIC_EVAL'):\n"
    "        file.write(' '.join(pd.read_csv(os.environ[name]).columns) + '\\n')\n"
)


def test_the_run_never_sees_a_known_after_column(tmp_path, home, capsys):
    workspace, config_path = sealed_project(
        tmp_path, COLUMN_RECORDER + PERFECT_CANDIDATE, known_after=[OUTCOME_AFTER]
    )
    capsys.readouterr()

    assert main(["eval", "--config", str(config_path)]) == 0

    seen = (workspace / "columns.txt").read_text(encoding="utf-8").splitlines()
    assert seen == [f"id x1 {TARGET}", "id x1"]


@pytest.mark.parametrize("changed", [[], [OUTCOME_AFTER, "x1"]])
def test_known_after_changed_after_sealing_is_refused(tmp_path, home, capsys, changed):
    workspace, config_path = sealed_project(
        tmp_path, PERFECT_CANDIDATE, known_after=[OUTCOME_AFTER]
    )
    set_known_after(config_path, changed)
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert "data.known_after" in error
    assert "fixed at seal" in error
    assert eval_entries(workspace) == []


def test_a_workspace_sealed_before_known_after_existed_still_evaluates(tmp_path, home, capsys):
    workspace, config_path = sealed_project(tmp_path, PERFECT_CANDIDATE)
    for manifest in [workspace / ".skeptic" / "manifest.json", *home.rglob("manifest.json")]:
        fields = json.loads(manifest.read_text(encoding="utf-8"))
        del fields["known_after"]
        manifest.write_text(json.dumps(fields, indent=2), encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["eval", "--config", str(config_path)])

    assert exit_code == 0, capsys.readouterr().err


def eval_entry(score, seed, status="ok", event="eval"):
    return {"event": event, "data": {"status": status, "score": score, "seed": seed}}


@pytest.mark.parametrize(("metric", "seed"), [("accuracy", 2), ("rmse", 1)])
def test_the_best_eval_is_the_first_best_scored_dev_eval(metric, seed):
    entries = [
        eval_entry(0.6, 1),
        eval_entry(0.9, 2),
        eval_entry(0.9, 3),
        eval_entry(0.99, 4, status="failed"),
        eval_entry(0.1, 5, event="verify"),
    ]

    scored = scored_evals(entries)

    assert [data["seed"] for data in scored] == [1, 2, 3]
    assert best_eval(scored, metric)["seed"] == seed
    assert best_eval([], metric) is None
