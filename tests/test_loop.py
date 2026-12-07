import json
import socket
import sys

import pytest

from project_files import write_config_file, write_dataset
from skeptic.cli import main

# x1 = index / 2 and the target is index % 2, so this rule is always right.
TRAIN_SCRIPT = """
import os
import pandas as pd
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
pd.DataFrame({"prediction": (rows["x1"] * 2).round().astype(int) % 2}).to_csv(
    os.environ["SKEPTIC_PREDICTIONS"], index=False
)
"""
# Stands in for a coding agent: edits train.py a little and keeps every prompt it was given.
FAKE_AGENT = """
import json, sys
from pathlib import Path
prompt_file, workspace, log = sys.argv[1:]
train = Path(workspace) / "train.py"
train.write_text(train.read_text(encoding="utf-8") + "# tuned\\n", encoding="utf-8")
prompts = json.loads(Path(log).read_text(encoding="utf-8")) if Path(log).exists() else []
prompts.append(Path(prompt_file).read_text(encoding="utf-8"))
Path(log).write_text(json.dumps(prompts), encoding="utf-8")
"""
FAILING_AGENT = """
import sys
from pathlib import Path
Path(sys.argv[3]).write_text("ran", encoding="utf-8")
print("agent gave up", file=sys.stderr)
sys.exit(4)
"""


class NetworkBlocked(AssertionError):
    pass


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


@pytest.fixture
def no_network(monkeypatch):
    """Opening a socket in this process fails the test; the agent runs in its own process."""

    def refuse(*_args, **_kwargs):
        raise NetworkBlocked("Skeptic tried to open a socket")

    monkeypatch.setattr(socket.socket, "__init__", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def project(tmp_path, seal=True):
    workspace = tmp_path / "Masaüstü" / "çalışma alanı"
    config_path = write_config_file(
        workspace,
        write_dataset(tmp_path / "raw" / "data.csv"),
        command=f'"{sys.executable}" train.py',
    )
    (workspace / "train.py").write_text(TRAIN_SCRIPT, encoding="utf-8")
    if seal:
        assert main(["init", "--config", str(config_path)]) == 0
    return workspace, config_path


def agent_command(tmp_path, source):
    script = tmp_path / "agent tools" / "agent.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(source, encoding="utf-8")
    log = tmp_path / "agent tools" / "log.json"
    return f'"{sys.executable}" "{script}" $prompt_file $workspace "{log}"', log


def eval_entries(workspace):
    lines = (workspace / ".skeptic" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == "eval"]


def test_three_iterations_record_three_evals(tmp_path, home, capsys):
    workspace, config_path = project(tmp_path)
    agent, _ = agent_command(tmp_path, FAKE_AGENT)
    capsys.readouterr()

    exit_code = main(["loop", "--config", str(config_path), "--agent", agent, "--iterations", "3"])

    assert exit_code == 0
    output = capsys.readouterr().out
    for number in (1, 2, 3):
        assert f"iteration {number}/3: dev accuracy 1.0000 (eval #{number})" in output
    assert "skeptic verify" in output
    entries = eval_entries(workspace)
    assert len(entries) == 3
    assert {entry["data"]["seed"] for entry in entries} == {0}
    assert (workspace / "train.py").read_text(encoding="utf-8").count("# tuned") == 3


def test_each_prompt_carries_the_last_dev_score_and_the_eval_count(tmp_path, home, capsys):
    _, config_path = project(tmp_path)
    agent, log = agent_command(tmp_path, FAKE_AGENT)
    task = tmp_path / "task.md"
    task.write_text("Raise the dev accuracy.\n", encoding="utf-8")

    main(
        [
            "loop",
            "--config",
            str(config_path),
            "--agent",
            agent,
            "--iterations",
            "2",
            "--prompt-file",
            str(task),
            "--seed",
            "5",
        ]
    )

    first, second = json.loads(log.read_text(encoding="utf-8"))
    assert first.startswith("Raise the dev accuracy.")
    assert "No dev eval has been scored yet" in first
    assert "accuracy 1.0000" in second
    assert "1 scored dev eval" in second


def test_skeptic_opens_no_socket_for_instructions_and_loop(tmp_path, home, no_network, capsys):
    workspace, config_path = project(tmp_path)
    agent, _ = agent_command(tmp_path, FAKE_AGENT)

    assert main(["instructions", "--config", str(config_path)]) == 0
    assert main(["loop", "--config", str(config_path), "--agent", agent, "--iterations", "1"]) == 0

    assert len(eval_entries(workspace)) == 1


def test_failing_agent_stops_the_loop_before_any_eval(tmp_path, home, capsys):
    workspace, config_path = project(tmp_path)
    agent, _ = agent_command(tmp_path, FAILING_AGENT)
    capsys.readouterr()

    exit_code = main(["loop", "--config", str(config_path), "--agent", agent, "--iterations", "3"])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "iteration 1/3" in captured.err
    assert "exit code 4" in captured.err
    assert "agent gave up" in captured.err
    assert "iteration 2/3" not in captured.out + captured.err
    assert eval_entries(workspace) == []


def test_agent_past_the_time_limit_stops_the_loop(tmp_path, home, capsys):
    workspace, config_path = project(tmp_path)
    agent, _ = agent_command(tmp_path, "import time\ntime.sleep(30)\n")
    capsys.readouterr()

    exit_code = main(["loop", "--config", str(config_path), "--agent", agent, "--timeout", "0.5"])

    assert exit_code == 1
    assert "0.5 s" in capsys.readouterr().err
    assert eval_entries(workspace) == []


def test_unknown_placeholder_is_refused_before_the_agent_runs(tmp_path, home, capsys):
    workspace, config_path = project(tmp_path)
    agent, log = agent_command(tmp_path, FAILING_AGENT)

    exit_code = main(["loop", "--config", str(config_path), "--agent", agent + " $foo"])

    assert exit_code == 1
    assert "$foo" in capsys.readouterr().err
    assert not log.exists()
    assert eval_entries(workspace) == []


def test_unsealed_workspace_is_refused_before_the_agent_runs(tmp_path, home, capsys):
    _, config_path = project(tmp_path, seal=False)
    agent, log = agent_command(tmp_path, FAILING_AGENT)

    exit_code = main(["loop", "--config", str(config_path), "--agent", agent])

    assert exit_code == 1
    assert "not sealed" in capsys.readouterr().err
    assert not log.exists()


@pytest.mark.parametrize("option", [["--iterations", "0"], ["--timeout", "0"]])
def test_iterations_and_timeout_must_be_positive(tmp_path, option, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["loop", "--agent", "agent", *option])

    assert exit_info.value.code == 2
