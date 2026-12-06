import shutil
import subprocess
import sysconfig
import tomllib
from pathlib import Path

import pytest

from skeptic.cli import main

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
