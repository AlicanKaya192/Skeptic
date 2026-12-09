"""``skeptic demo``: the churn example from the installed package, in a folder of its own."""

import io
import sys
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

from skeptic.cli import build_parser, main
from skeptic.config import load_config
from skeptic.demo import HOME_DIR, run_demo
from skeptic.runner.base import parse_command

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "own-leaky-churn"
# The demo's files and the example's files they copy.
COPIES = {
    "churn.csv": EXAMPLE / "data" / "churn.csv",
    "leaky.py": EXAMPLE / "leaky" / "train.py",
    "honest.py": EXAMPLE / "honest" / "train.py",
}
USER_ERROR_EXIT_CODE = 1
REPORT = "skeptic-report.md"


def snapshot(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """One demo run, in a folder whose path has a space and Turkish letters, as on Windows."""
    root = tmp_path_factory.mktemp("demo")
    real_home = root / "real home"
    (real_home / "projects").mkdir(parents=True)
    (real_home / "settings.json").write_text('{"update_check": false}\n', encoding="utf-8")
    target = root / "Çalışma ğüşiöç klasörü" / "skeptic demo"
    target.mkdir(parents=True)  # an empty folder is accepted
    before = snapshot(real_home)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SKEPTIC_HOME", str(real_home))
        # Nothing on PATH may stand in for the interpreter that runs Skeptic.
        patch.setenv("PATH", "")
        out = io.StringIO()
        exit_code = run_demo(target, out)
    return {
        "target": target,
        "exit_code": exit_code,
        "output": out.getvalue(),
        "real_home": real_home,
        "before": before,
    }


def verdict_line(report: Path) -> str:
    lines = report.read_text(encoding="utf-8").splitlines()
    return next(line for line in lines if line.startswith("**Verdict"))


def test_the_demo_finishes_and_names_both_verdicts(demo):
    output = demo["output"]

    assert demo["exit_code"] == 0
    leaky = next(line for line in output.splitlines() if line.startswith("leaky "))
    honest = next(line for line in output.splitlines() if line.startswith("honest "))
    assert "not verified" in leaky
    assert "verified (not isolated)" in honest
    blocking = next(line for line in output.splitlines() if "blocking:" in line)
    codes = blocking.split("blocking:")[1].strip().split(", ")
    assert "leakage.reads_raw_dataset" in codes
    assert len(codes) == len(set(codes)), "each blocking code is named once"


def test_the_reports_hold_the_two_verdicts(demo):
    target = demo["target"]

    assert verdict_line(target / "leaky" / REPORT) == "**Verdict: not verified**"
    assert "leakage.reads_raw_dataset" in (target / "leaky" / REPORT).read_text(encoding="utf-8")
    assert verdict_line(target / "honest" / REPORT) == "**Verdict: verified (not isolated)**"


def test_the_honest_gain_is_measured_against_the_starting_model(demo):
    report = (demo["target"] / "honest" / REPORT).read_text(encoding="utf-8")

    assert "baseline.py" in report
    assert "constant prediction" not in report


def test_the_demo_keeps_its_vault_in_its_own_home(demo):
    target, real_home = demo["target"], demo["real_home"]

    assert snapshot(real_home) == demo["before"]
    for workspace in ("leaky", "honest"):
        assert any((target / HOME_DIR / workspace / "projects").iterdir())
        assert not (target / HOME_DIR).is_relative_to(target / workspace)


def test_the_command_runs_the_interpreter_that_runs_skeptic(demo):
    for workspace in ("leaky", "honest"):
        config = load_config(demo["target"] / workspace / "skeptic.toml")
        assert parse_command(config.run.command) == [sys.executable, "train.py"]
        assert parse_command(config.baseline) == [sys.executable, "baseline.py"]


def test_a_folder_with_files_is_refused_and_left_as_it_was(tmp_path):
    (tmp_path / "notes.txt").write_text("keep me\n", encoding="utf-8")
    before = snapshot(tmp_path)

    exit_code = run_demo(tmp_path, io.StringIO())

    assert exit_code == USER_ERROR_EXIT_CODE
    assert snapshot(tmp_path) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["notes.txt"]


def test_a_file_in_place_of_the_folder_is_refused(tmp_path):
    target = tmp_path / "skeptic-demo"
    target.write_text("not a folder\n", encoding="utf-8")

    assert run_demo(target, io.StringIO()) == USER_ERROR_EXIT_CODE
    assert target.read_text(encoding="utf-8") == "not a folder\n"


def test_the_command_line_refuses_a_folder_with_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SKEPTIC_HOME", str(tmp_path / "home"))
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "train.py").write_text("print('mine')\n", encoding="utf-8")

    exit_code = main(["demo", "--dir", str(tmp_path / "demo")])

    assert exit_code == USER_ERROR_EXIT_CODE
    assert "not empty" in capsys.readouterr().err
    assert not (tmp_path / "home").exists()


def test_the_demo_makes_no_update_check_in_the_users_home(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("skeptic.cli.notify", lambda *args: calls.append(args))
    (tmp_path / "notes.txt").write_text("keep me\n", encoding="utf-8")

    main(["demo", "--dir", str(tmp_path)])

    assert calls == []


def test_the_default_folder_is_skeptic_demo_in_the_current_folder():
    assert build_parser().parse_args(["demo"]).dir == Path("skeptic-demo")


def test_the_packaged_files_match_the_example_they_copy():
    package = files("skeptic._demo")

    for name, source in COPIES.items():
        assert package.joinpath(name).read_bytes() == source.read_bytes(), name


def test_the_package_data_setting_ships_every_demo_file_that_is_not_a_module():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = pyproject["tool"]["setuptools"]["package-data"]["skeptic._demo"]
    folder = ROOT / "src" / "skeptic" / "_demo"

    data = [path for path in folder.iterdir() if path.is_file() and path.suffix != ".py"]
    assert data
    assert [path.name for path in data if not any(path.match(p) for p in patterns)] == []
