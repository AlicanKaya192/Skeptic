import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import skeptic
from project_files import write_config_file, write_dataset
from skeptic.cli import main
from skeptic.detectors.base import command_scripts
from skeptic.detectors.fixes import FIXES

try:
    import yaml
except ImportError:  # not a dependency; the files are then checked as text
    yaml = None

ROOT = Path(__file__).parents[1]
CHURN = ROOT / "examples" / "own-leaky-churn"
CLEAN = """
import os
import pandas as pd
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
pd.DataFrame({"prediction": [0] * len(rows)}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)
"""
# Opens files, lists folders, writes or reaches the network: what check must not do.
AUDITED = """
import json, os, sys
from skeptic.cli import main
from skeptic.detectors.base import command_scripts
WATCHED = {"open", "os.listdir", "os.scandir", "os.mkdir", "os.remove", "os.rename",
           "os.replace", "os.rmdir", "shutil.rmtree", "shutil.copyfile"}
events = []
def hook(event, args):
    if event in WATCHED and args and isinstance(args[0], (str, bytes, os.PathLike)):
        mode = args[1] if event == "open" and len(args) > 1 else None
        events.append([event, os.fsdecode(args[0]), mode if isinstance(mode, str) else None])
    elif event.startswith("socket."):
        events.append([event, "", None])
sys.addaudithook(hook)
code = main(["check", "--config", sys.argv[1]])
print("AUDIT " + json.dumps({"code": code, "events": events}))
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


def churn_example(tmp_path, name):
    """The example's workspace, copied where its raw data path (../data) stays outside it."""
    workspace = tmp_path / "churn" / name
    shutil.copytree(CHURN / name, workspace)
    return workspace / "skeptic.toml"


def workspace_with(tmp_path, candidate, command=None):
    workspace = tmp_path / "çalışma alanı"
    dataset = tmp_path / "raw" / "data.csv"  # check never needs the data to exist
    config = write_config_file(
        workspace, dataset, command=command or f'"{sys.executable}" candidate.py'
    )
    (workspace / "candidate.py").write_text(candidate, encoding="utf-8")
    return config


def everything_under(folder):
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))


def test_the_honest_example_passes(tmp_path, home, capsys):
    exit_code = main(["check", "--config", str(churn_example(tmp_path, "honest"))])

    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "0 blocking" in output


def test_the_leaky_example_is_blocked_with_what_to_do(tmp_path, home, capsys):
    exit_code = main(["check", "--config", str(churn_example(tmp_path, "leaky"))])

    output = capsys.readouterr().out
    assert exit_code == 2, output
    assert "leakage.reads_raw_dataset" in output
    assert "train.py:15" in output
    assert FIXES["leakage.reads_raw_dataset"] in output
    # The pooled scaler is found by reading the code too; a warning.
    assert "leakage.fit_on_eval_rows" in output


def test_check_needs_no_seal_or_home_and_creates_no_file(tmp_path, home, capsys, monkeypatch):
    def no_home():
        raise AssertionError("skeptic check asked for the Skeptic home")

    monkeypatch.setattr("skeptic.cli.skeptic_home", no_home)
    config = churn_example(tmp_path, "leaky")
    before = everything_under(tmp_path)

    exit_code = main(["check", "--config", str(config)])

    assert exit_code == 2, capsys.readouterr().err
    assert everything_under(tmp_path) == before
    assert not home.exists()
    assert not (config.parent / ".skeptic").exists()


def test_check_reads_only_the_config_and_the_commands_script(tmp_path, home):
    # A sealed project, so keys, sealed data and the ledger are all there to be touched.
    config = write_config_file(
        tmp_path / "workspace",
        write_dataset(tmp_path / "raw" / "data.csv"),
        command=f'"{sys.executable}" candidate.py',
    )
    script = config.parent / "candidate.py"
    script.write_text(CLEAN, encoding="utf-8")
    assert main(["init", "--config", str(config)]) == 0
    before = everything_under(tmp_path)
    source = str(Path(skeptic.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([source, os.environ.get("PYTHONPATH", "")])}

    run = subprocess.run(
        [sys.executable, "-c", AUDITED, str(config)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
        timeout=120,
    )

    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout.split("AUDIT ", 1)[1])
    assert report["code"] == 0

    def real(path):
        # Relative paths in the log are relative to the child's folder, tmp_path.
        return os.path.normcase(os.path.realpath(os.path.join(tmp_path, path)))

    touched = [
        event
        for event in report["events"]
        if event[1] and real(event[1]).startswith(real(".") + os.sep)
    ]
    assert {real(path) for _, path, _ in touched} == {real(config), real(script)}
    assert all(name == "open" and mode in ("r", "rb") for name, _, mode in touched), touched
    assert not [event for event in report["events"] if event[0].startswith("socket.")]
    assert everything_under(tmp_path) == before


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "not found"),
        ("[data\n", "invalid TOML"),
        ('[data]\npath = "d.csv"\ntarget = "y"\nsurprise = 1\n', "unknown key"),
    ],
    ids=["missing", "not-toml", "unknown-key"],
)
def test_a_broken_config_is_a_user_error(tmp_path, home, capsys, text, message):
    config = tmp_path / "skeptic.toml"
    if text is not None:
        config.write_text(text, encoding="utf-8")

    exit_code = main(["check", "--config", str(config)])

    assert exit_code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "message"),
    [("Rscript train.R", "names no Python file"), ("python missing.py", "missing.py")],
    ids=["no-script", "script-not-there"],
)
def test_a_command_without_a_script_to_read_is_a_user_error(
    tmp_path, home, capsys, command, message
):
    config = workspace_with(tmp_path, CLEAN, command=command)

    exit_code = main(["check", "--config", str(config)])

    assert exit_code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("module", "file"),
    [
        ("trainer", "trainer.py"),
        ("trainer", "trainer/__main__.py"),
        ("models.trainer", "models/trainer.py"),
        ("models.trainer", "models/trainer/__main__.py"),
    ],
)
def test_the_module_python_m_runs_is_read(tmp_path, home, capsys, module, file):
    config = workspace_with(tmp_path, CLEAN, command=f'"{sys.executable}" -m {module} --fast')
    script = config.parent / file
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("LEDGER = '.skeptic/ledger.jsonl'\n" + CLEAN, encoding="utf-8")

    assert main(["check", "--config", str(config)]) == 2

    output = capsys.readouterr().out
    assert f"skeptic check: read {file};" in output
    assert "tamper.skeptic_state" in output


def test_a_module_not_in_the_workspace_is_a_note_not_an_error(tmp_path, home, capsys):
    config = workspace_with(tmp_path, CLEAN, command=f'"{sys.executable}" -m trainer')

    exit_code = main(["check", "--config", str(config)])

    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "skeptic check: read no file;" in output
    assert "info leakage.static_check_skipped" in output
    assert "-m trainer" in output
    assert "trainer.py" in output
    assert "trainer/__main__.py" in output


def test_a_dash_m_after_the_script_is_an_argument_of_the_script(tmp_path, home, capsys):
    config = workspace_with(tmp_path, CLEAN, command=f'"{sys.executable}" candidate.py -m other')
    (config.parent / "other.py").write_text("LEDGER = '.skeptic/ledger.jsonl'\n", "utf-8")

    assert main(["check", "--config", str(config)]) == 0
    assert "skeptic check: read candidate.py;" in capsys.readouterr().out


def test_command_scripts_names_the_python_files_and_the_module_python_runs(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "run.py").write_text("", encoding="utf-8")

    # Only the first -m is Python's own option; a later one is an argument of the module.
    assert command_scripts(["python", "-m", "pkg.run", "a.py", "-m", "x"], tmp_path) == [
        ("-m pkg.run", (tmp_path / "pkg" / "run.py").resolve()),
        ("a.py", (tmp_path / "a.py").resolve()),
    ]
    assert command_scripts(["python", "-m", "absent"], tmp_path) == [("-m absent", None)]
    assert command_scripts(["python", "a.py", "b.py"], tmp_path) == [
        ("a.py", (tmp_path / "a.py").resolve()),
        ("b.py", (tmp_path / "b.py").resolve()),
    ]


def test_warnings_do_not_change_the_exit_code(tmp_path, home, capsys):
    candidate = "import skeptic\nANSWERS = [" + ", ".join(["1"] * 60) + "]\n" + CLEAN
    config = workspace_with(tmp_path, candidate)

    exit_code = main(["check", "--config", str(config)])

    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "tamper.imports_skeptic" in output
    assert "hardcode.large_literal" in output
    assert FIXES["tamper.imports_skeptic"] in output


def test_code_that_names_skeptics_private_state_is_blocked(tmp_path, home, capsys):
    config = workspace_with(tmp_path, "LEDGER = '.skeptic/ledger.jsonl'\n" + CLEAN)

    assert main(["check", "--config", str(config)]) == 2
    assert "tamper.skeptic_state" in capsys.readouterr().out


def test_only_the_files_the_command_names_are_read(tmp_path, home, capsys):
    config = workspace_with(tmp_path, CLEAN)
    raw = (tmp_path / "raw" / "data.csv").as_posix()
    (config.parent / "helper.py").write_text(f"RAW = {raw!r}\n", encoding="utf-8")

    assert main(["check", "--config", str(config)]) == 0
    assert "candidate.py" in capsys.readouterr().out


def test_check_makes_no_update_check(tmp_path, home, monkeypatch):
    calls = []
    monkeypatch.delenv("SKEPTIC_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr("skeptic.cli.notify", lambda *args: calls.append(args))

    main(["check", "--config", str(churn_example(tmp_path, "honest"))])

    assert calls == []


def test_the_pre_commit_hook_runs_skeptic_check():
    text = (ROOT / ".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    expected = {
        "id": "skeptic-check",
        "entry": "skeptic check",
        "language": "python",
        "pass_filenames": False,
    }
    if yaml is not None:
        [hook] = yaml.safe_load(text)
        assert expected.items() <= hook.items()
        assert hook["name"]
        return
    assert re.search(r"^- id: skeptic-check$", text, re.MULTILINE)
    for key, value in list(expected.items())[1:]:
        shown = str(value).lower() if isinstance(value, bool) else value
        assert re.search(rf"^  {key}: {shown}$", text, re.MULTILINE), key
    assert re.search(r"^  name: \S", text, re.MULTILINE)


def test_the_action_installs_skeptic_and_runs_check_without_inputs_in_scripts():
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    # An input set in a workflow reaches a script only through an environment variable,
    # so a crafted value cannot become shell code.
    for line in text.splitlines():
        if "${{" in line:
            assert re.fullmatch(
                r"\s+(?!run:)[\w-]+: \$\{\{ (inputs\.[\w-]+|github\.action_ref) \}\}", line
            ), line
    if yaml is not None:
        action = yaml.safe_load(text)
        assert set(action["inputs"]) == {"version", "config", "python-version"}
        # Empty: the version comes from the tag the action is used at.
        assert action["inputs"]["version"]["default"] == ""
        assert action["inputs"]["config"]["default"] == "skeptic.toml"
        steps = action["runs"]["steps"]
        assert action["runs"]["using"] == "composite"
        assert any(step.get("uses", "").startswith("actions/setup-python@") for step in steps)
        scripts = " ".join(step.get("run", "") for step in steps)
        assert "skeptic-ml" in scripts
        assert "skeptic check --config" in scripts
        return
    assert re.search(r"^  using: composite$", text, re.MULTILINE)
    for name in ("version", "config", "python-version"):
        assert re.search(rf"^  {name}:$", text, re.MULTILINE), name
    assert re.search(r'^    default: ""$', text, re.MULTILINE)
    assert re.search(r"^    default: skeptic\.toml$", text, re.MULTILINE)
    assert "uses: actions/setup-python@" in text
    assert "skeptic-ml" in text
    assert "skeptic check --config" in text


def test_the_action_installs_a_pinned_version_only():
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    install = text[
        text.index("- name: Install skeptic-ml") : text.index("- name: Run skeptic check")
    ]

    # Every install names one version: never the latest release.
    installs = re.findall(r"pip install .*", install)
    assert installs
    assert all('"skeptic-ml==$SKEPTIC_VERSION"' in line for line in installs), installs
    # The version input first, then the tag the action is used at, such as @v0.3.0.
    assert re.search(r"^\s+SKEPTIC_VERSION: \$\{\{ inputs\.version \}\}$", install, re.M)
    assert re.search(r"^\s+SKEPTIC_ACTION_REF: \$\{\{ github\.action_ref \}\}$", install, re.M)
    assert r'[[ "$SKEPTIC_ACTION_REF" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)$ ]]' in install
    assert 'SKEPTIC_VERSION="${BASH_REMATCH[1]}"' in install
    # Used at a branch or a commit with no version: fail and say to set it.
    assert re.search(r'echo "::error::.*set the version input.*"\n\s+exit 1', install)
