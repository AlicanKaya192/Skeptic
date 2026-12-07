import shutil
import subprocess
import sysconfig
import tomllib
from pathlib import Path

import pytest

from project_files import (
    OUTCOME_AFTER,
    add_outcome_after,
    set_known_after,
    write_config_file,
    write_dataset,
)
from skeptic.cli import main
from skeptic.vault import read_manifest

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
