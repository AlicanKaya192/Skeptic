import io
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from project_files import (
    OUTCOME_AFTER,
    add_outcome_after,
    set_known_after,
    write_config_file,
    write_dataset,
)
from skeptic import cli, update
from skeptic.cli import main
from skeptic.config import load_config
from skeptic.vault import plan_split, read_manifest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
SUBPROCESS_TIMEOUT_S = 30


def pyproject_version() -> str:
    with PYPROJECT.open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def test_version_flag_prints_pyproject_version_and_exits_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"skeptic {pyproject_version()}"


def test_installed_console_script_prints_pyproject_version():
    script = shutil.which("skeptic", path=sysconfig.get_path("scripts"))
    assert script is not None, "skeptic console script not found; run: pip install -e ."

    result = subprocess.run(
        [script, "--version"],
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == f"skeptic {pyproject_version()}"


def test_no_arguments_prints_usage_and_exits_zero(capsys):
    assert main([]) == 0
    assert "usage: skeptic" in capsys.readouterr().out


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


def test_init_seals_the_workspace_and_reports_the_split(tmp_path, home, capsys):
    workspace = tmp_path / "project"
    config_path = write_config_file(workspace, write_dataset(tmp_path / "raw" / "data.csv"))

    exit_code = main(["init", "--config", str(config_path)])

    assert exit_code == 0
    assert read_manifest(workspace).rows == {"train": 60, "dev": 20, "holdout": 20}
    output = capsys.readouterr().out
    assert "train 60" in output
    assert "holdout 20" in output


def test_init_reads_skeptic_toml_from_the_current_folder(tmp_path, home, monkeypatch):
    workspace = tmp_path / "project"
    write_config_file(workspace, write_dataset(tmp_path / "raw" / "data.csv"))
    monkeypatch.chdir(workspace)

    assert main(["init"]) == 0
    assert read_manifest(workspace).rows["holdout"] == 20


def test_init_reports_a_user_error_on_stderr_with_exit_code_one(tmp_path, home, capsys):
    workspace = tmp_path / "project"
    dataset = write_dataset(workspace / "data.csv")
    config_path = write_config_file(workspace, dataset)

    exit_code = main(["init", "--config", str(config_path)])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert error.startswith("skeptic: error:")
    assert "inside the workspace" in error
    assert "Traceback" not in error


def test_init_works_with_turkish_and_space_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("SKEPTIC_HOME", str(tmp_path / "ev dizini ı"))
    workspace = tmp_path / "Masaüstü" / "çalışma alanı"
    dataset = write_dataset(tmp_path / "veri ğüş" / "müşteri.csv")
    config_path = write_config_file(workspace, dataset)

    assert main(["init", "--config", str(config_path)]) == 0
    assert read_manifest(workspace).rows["train"] == 60


def test_file_system_error_is_reported_without_a_traceback(tmp_path, monkeypatch, capsys):
    blocked_home = tmp_path / "home-is-a-file"
    blocked_home.write_text("not a folder", encoding="utf-8")
    monkeypatch.setenv("SKEPTIC_HOME", str(blocked_home))
    workspace = tmp_path / "project"
    config_path = write_config_file(workspace, write_dataset(tmp_path / "raw" / "data.csv"))

    exit_code = main(["init", "--config", str(config_path)])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert error.startswith("skeptic: error:")
    assert "home-is-a-file" in error


def test_init_names_a_column_that_alone_predicts_the_target(tmp_path, home, capsys):
    dataset = add_outcome_after(write_dataset(tmp_path / "raw" / "data.csv"))
    config_path = write_config_file(tmp_path / "project", dataset)

    assert main(["init", "--config", str(config_path)]) == 0

    output = capsys.readouterr().out
    assert "predict the target best: outcome_after (1.00)." in output
    assert "[data] known_after" in output


def test_init_names_no_column_when_none_predicts_the_target_well(tmp_path, home, capsys):
    config_path = write_config_file(tmp_path / "project", write_dataset(tmp_path / "data.csv"))

    assert main(["init", "--config", str(config_path)]) == 0

    assert "known_after" not in capsys.readouterr().out


def test_init_does_not_name_a_known_after_column(tmp_path, home, capsys):
    dataset = add_outcome_after(write_dataset(tmp_path / "raw" / "data.csv"))
    config_path = write_config_file(tmp_path / "project", dataset)
    set_known_after(config_path, [OUTCOME_AFTER])

    assert main(["init", "--config", str(config_path)]) == 0

    assert OUTCOME_AFTER not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("column", "reason"), [("absent", "not a column of"), ("churned", "the data.target column")]
)
def test_init_refuses_a_known_after_column_it_cannot_drop(tmp_path, home, capsys, column, reason):
    workspace = tmp_path / "project"
    config_path = write_config_file(workspace, write_dataset(tmp_path / "raw" / "data.csv"))
    set_known_after(config_path, [column])

    exit_code = main(["init", "--config", str(config_path)])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert "data.known_after" in error
    assert reason in error
    assert not (workspace / ".skeptic").exists()
    assert not home.exists()


def add_dates(dataset: Path) -> Path:
    frame = pd.read_csv(dataset)
    frame.insert(0, "date", pd.date_range("2024-01-01", periods=len(frame)).strftime("%Y-%m-%d"))
    frame.to_csv(dataset, index=False)
    return dataset


@pytest.fixture
def dated(tmp_path):
    """A project whose dataset has a date column that the split does not use."""
    workspace = tmp_path / "project"
    dataset = add_dates(write_dataset(tmp_path / "raw" / "data.csv"))
    return workspace, write_config_file(workspace, dataset)


@pytest.fixture
def terminal(monkeypatch):
    """A person at the terminal who answers the next question with ``answer``."""

    def answer(text: str) -> None:
        monkeypatch.setattr(cli, "_is_terminal", lambda: True)
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))

    return answer


def test_dry_run_names_the_date_column_and_writes_nothing(tmp_path, home, dated, capsys):
    workspace, config_path = dated

    exit_code = main(["init", "--dry-run", "--config", str(config_path)])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert 'split.time_column = "date"' in captured.err
    assert "train 60, dev 20 (labels hidden), holdout 20" in captured.out
    assert "nothing was written" in captured.out
    assert not (workspace / ".skeptic").exists()
    assert not home.exists()


def test_dry_run_with_the_time_column_set_gives_no_warning(tmp_path, home, capsys):
    workspace = tmp_path / "project"
    dataset = add_dates(write_dataset(tmp_path / "raw" / "data.csv"))
    config_path = write_config_file(workspace, dataset)
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(text.replace("[split]\n", '[split]\ntime_column = "date"\n'), "utf-8")

    assert main(["init", "--dry-run", "--config", str(config_path)]) == 0

    assert "warning" not in capsys.readouterr().err


def test_init_without_a_terminal_warns_before_it_seals(home, dated, capsys, monkeypatch):
    workspace, config_path = dated
    monkeypatch.setattr(cli, "_is_terminal", lambda: False)
    monkeypatch.setattr(sys, "stderr", sys.stdout)  # one stream, so the order shows

    exit_code = main(["init", "--config", str(config_path)])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert read_manifest(workspace).rows["holdout"] == 20
    assert output.index("split.time_column") < output.index("Sealed")


@pytest.mark.parametrize("answer", ["n\n", "\n", ""])
def test_init_at_a_terminal_seals_nothing_unless_told_yes(home, dated, capsys, terminal, answer):
    workspace, config_path = dated
    terminal(answer)

    exit_code = main(["init", "--config", str(config_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Seal anyway? [y/N]" in captured.out
    assert "--dry-run" in captured.err
    assert "split.time_column" in captured.err
    assert not (workspace / ".skeptic").exists()
    assert not home.exists()


@pytest.mark.parametrize("answer", ["y\n", "Y\n", "yes\n", "YES\n"])
def test_init_at_a_terminal_seals_when_told_yes(home, dated, capsys, terminal, answer):
    workspace, config_path = dated
    terminal(answer)

    assert main(["init", "--config", str(config_path)]) == 0

    assert read_manifest(workspace).rows["holdout"] == 20


def test_init_at_a_terminal_asks_nothing_without_a_warning(tmp_path, home, capsys, terminal):
    config_path = write_config_file(tmp_path / "project", write_dataset(tmp_path / "data.csv"))
    terminal("")

    assert main(["init", "--config", str(config_path)]) == 0

    assert "Seal anyway" not in capsys.readouterr().out


def test_init_at_a_terminal_does_not_ask_about_repeated_rows_alone(
    tmp_path, home, capsys, terminal
):
    # No split setting can keep copies apart, so the warning is printed and nothing is asked.
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    data = pd.read_csv(dataset)
    data.loc[1:5, "x1"] = data.loc[0, "x1"]
    data.to_csv(dataset, index=False)
    config_path = write_config_file(tmp_path / "project", dataset)
    terminal("")

    assert main(["init", "--config", str(config_path)]) == 0

    captured = capsys.readouterr()
    assert "same features" in captured.err
    assert "Seal anyway" not in captured.out


def test_init_names_strong_columns_before_it_seals(tmp_path, home, capsys):
    dataset = add_outcome_after(write_dataset(tmp_path / "raw" / "data.csv"))
    config_path = write_config_file(tmp_path / "project", dataset)

    assert main(["init", "--config", str(config_path)]) == 0

    output = capsys.readouterr().out
    assert output.index("outcome_after (1.00)") < output.index("Sealed")


def test_strong_column_hint_does_not_read_the_holdout_rows(tmp_path, home, capsys):
    # The column gives the target away on the holdout rows only; elsewhere it is constant.
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    config_path = write_config_file(tmp_path / "project", dataset)
    text = config_path.read_text(encoding="utf-8").replace("holdout = 0.2", "holdout = 0.5")
    config_path.write_text(text, encoding="utf-8")
    holdout = plan_split(load_config(config_path), home).parts.holdout.index
    frame = pd.read_csv(dataset)
    frame["holdout_only"] = 0.5
    frame.loc[holdout, "holdout_only"] = frame.loc[holdout, "churned"]
    frame.to_csv(dataset, index=False)

    assert main(["init", "--config", str(config_path)]) == 0

    assert "holdout_only" not in capsys.readouterr().out


def test_dry_run_skips_the_update_check_so_it_writes_nothing(tmp_path, home, capsys, monkeypatch):
    monkeypatch.delenv("SKEPTIC_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr("skeptic.cli.__version__", "0.2.0")
    monkeypatch.setattr(update, "_stdout_is_terminal", lambda: True)
    monkeypatch.setattr(update, "http_get", lambda url, agent: b"{}")
    config_path = write_config_file(tmp_path / "project", write_dataset(tmp_path / "data.csv"))

    assert main(["init", "--dry-run", "--config", str(config_path)]) == 0

    assert not home.exists()


def test_ctrl_c_at_the_question_seals_nothing_and_shows_no_traceback(
    home, dated, capsys, terminal, monkeypatch
):
    workspace, config_path = dated
    terminal("")

    def interrupted(question):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupted)

    exit_code = main(["init", "--config", str(config_path)])

    assert exit_code == 1
    assert "Traceback" not in capsys.readouterr().err
    assert not (workspace / ".skeptic").exists()
