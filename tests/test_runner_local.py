import contextlib
import json
import sys
import time
from pathlib import Path

import pytest

from skeptic.runner import local
from skeptic.runner._access import LOG_ENV
from skeptic.runner.base import (
    CommandSpec,
    Limits,
    RunnerError,
    RunResult,
    SplitView,
    build_argv,
    parse_command,
)
from skeptic.runner.local import LocalRunner, child_environment
from skeptic.runner.process import READER_JOIN_S

QUICK = Limits(timeout_s=30)
SLOW_RUN_BOUND_S = 20
GRANDCHILD_SLEEP_S = 4


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "çalışma alanı"
    folder.mkdir()
    return folder


@pytest.fixture
def data(workspace):
    data_dir = workspace / ".skeptic" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "train.csv").write_text("x,y\n1,0\n", encoding="utf-8")
    (data_dir / "dev_features.csv").write_text("x\n2\n", encoding="utf-8")
    return SplitView(train=data_dir / "train.csv", features=data_dir / "dev_features.csv")


def run_script(workspace, data, body, limits=QUICK, arguments=""):
    script = workspace / "candidate.py"
    script.write_text(body, encoding="utf-8")
    spec = CommandSpec(
        command=f'"{sys.executable}" candidate.py {arguments}',
        workdir=workspace,
        predictions=workspace / "predictions.csv",
    )
    return LocalRunner().run(spec, data, seed=11, limits=limits)


def test_successful_run_reports_ok_and_its_output(workspace, data):
    result = run_script(workspace, data, "print('trained')")

    assert result.status == "ok"
    assert result.exit_code == 0
    assert result.stdout.strip() == "trained"


def test_nonzero_exit_is_reported_as_failed_with_stderr(workspace, data):
    result = run_script(workspace, data, "import sys\nsys.exit('bad input')")

    assert result.status == "failed"
    assert result.exit_code == 1
    assert "bad input" in result.stderr


def test_placeholders_and_environment_give_the_split_paths_and_seed(workspace, data):
    body = (
        "import json, os, sys\n"
        "names = ['SKEPTIC_TRAIN', 'SKEPTIC_EVAL', 'SKEPTIC_PREDICTIONS', 'SKEPTIC_SEED']\n"
        "print(json.dumps({'argv': sys.argv[1:], 'env': [os.environ[n] for n in names]}))\n"
    )

    result = run_script(
        workspace, data, body, arguments="--train {train} --eval={eval} {predictions} {seed}"
    )

    seen = json.loads(result.stdout)
    expected = [str(data.train), str(data.features), str(workspace / "predictions.csv"), "11"]
    assert seen["argv"] == ["--train", expected[0], f"--eval={expected[1]}", *expected[2:]]
    assert seen["env"] == expected


def test_run_starts_in_the_workspace(workspace, data):
    result = run_script(workspace, data, "import os\nprint(os.getcwd())")

    assert Path(result.stdout.strip()) == workspace


def test_endless_candidate_is_stopped_at_the_time_limit(workspace, data):
    started = time.monotonic()

    result = run_script(workspace, data, "while True:\n    pass\n", limits=Limits(timeout_s=2))

    assert result.status == "timeout"
    assert time.monotonic() - started < SLOW_RUN_BOUND_S


def test_timeout_also_stops_processes_the_candidate_started(workspace, data):
    survivor_marker = workspace / "grandchild-survived"
    grandchild = (
        f"import time, pathlib; time.sleep({GRANDCHILD_SLEEP_S}); "
        f"pathlib.Path({str(survivor_marker)!r}).touch()"
    )
    body = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {grandchild!r}])\n"
    started = time.monotonic()

    result = run_script(workspace, data, body, limits=Limits(timeout_s=1))

    assert result.status == "timeout"
    # Killed processes close their pipes at once, so no reader has to give up waiting.
    assert time.monotonic() - started < 1 + READER_JOIN_S
    time.sleep(GRANDCHILD_SLEEP_S + 1 - (time.monotonic() - started))
    assert not survivor_marker.exists()


def test_secrets_in_the_environment_do_not_reach_the_candidate(workspace, data, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "sk-should-never-leak")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-should-never-leak")
    monkeypatch.setenv("SKEPTIC_HOME", str(workspace.parent / "secret home"))
    monkeypatch.setenv("HARMLESS_SETTING", "kept")

    result = run_script(workspace, data, "import os\nprint(dict(os.environ))")

    assert "should-never-leak" not in result.stdout
    assert "secret home" not in result.stdout
    assert "kept" in result.stdout


def test_huge_output_is_cut_at_the_limit_without_blocking(workspace, data):
    body = "import sys\nsys.stdout.write('x' * 5_000_000)\n"

    result = run_script(workspace, data, body, limits=Limits(timeout_s=30, output_bytes=1000))

    assert result.status == "ok"
    assert len(result.stdout) == 1000
    assert result.output_truncated is True


def test_unknown_program_is_a_user_error(workspace, data):
    spec = CommandSpec(
        command="no-such-program-skeptic train.py",
        workdir=workspace,
        predictions=workspace / "p.csv",
    )

    with pytest.raises(RunnerError, match="no-such-program-skeptic"):
        LocalRunner().run(spec, data, seed=0, limits=QUICK)


def test_empty_command_is_a_user_error():
    with pytest.raises(RunnerError, match="empty"):
        parse_command("   ")


def test_quoted_arguments_with_spaces_stay_whole():
    assert parse_command('python "my script.py" --name "çalışma alanı"') == [
        "python",
        "my script.py",
        "--name",
        "çalışma alanı",
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows command-line rules")
def test_windows_paths_keep_their_backslashes():
    assert parse_command(r"C:\tools\python.exe C:\data\train.py") == [
        r"C:\tools\python.exe",
        r"C:\data\train.py",
    ]


def test_python_candidates_can_print_any_character_to_the_captured_output(workspace, data):
    result = run_script(workspace, data, "print('done \u2713 çalışma')")

    assert result.status == "ok"
    assert result.stdout.strip() == "done \u2713 çalışma"


def test_users_own_python_io_encoding_is_kept(workspace, data, monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "latin-1")

    result = run_script(workspace, data, "import os\nprint(os.environ['PYTHONIOENCODING'])")

    assert result.stdout.strip() == "latin-1"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DB_PASS", "hunter2"),
        ("SMTP_PASS", "hunter2"),
        ("MYSQL_PWD", "hunter2"),
        ("CI_JOB_JWT", "eyJhbGciOi"),
        ("SENTRY_DSN", "https://abc@o1.ingest.sentry.io/1"),
        ("AZURE_STORAGE_CONNECTION_STRING", "AccountKey=abc"),
        ("DATABASE_URL", "postgres://user:hunter2@db:5432/app"),
        ("HTTPS_PROXY", "http://user:hunter2@proxy:3128"),
    ],
)
def test_common_credential_variables_are_removed(name, value):
    assert name not in child_environment({name: value}, {})


@pytest.mark.parametrize(
    ("name", "value"), [("PWD", "/home/u"), ("HTTPS_PROXY", "http://proxy:3128")]
)
def test_ordinary_variables_are_kept(name, value):
    assert child_environment({name: value}, {})[name] == value


def test_placeholder_text_inside_a_path_is_not_filled_again():
    values = {"train": r"C:\w{seed}\train.csv", "seed": "7"}

    assert build_argv("python t.py {train} {seed}", values) == [
        "python",
        "t.py",
        r"C:\w{seed}\train.csv",
        "7",
    ]


def test_processes_left_behind_after_a_normal_exit_are_stopped(workspace, data):
    survivor_marker = workspace / "left-behind-survived"
    grandchild = (
        f"import time, pathlib; time.sleep({GRANDCHILD_SLEEP_S}); "
        f"pathlib.Path({str(survivor_marker)!r}).touch()"
    )
    body = f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {grandchild!r}])\n"
    started = time.monotonic()

    result = run_script(workspace, data, body)

    assert result.status == "ok"
    assert time.monotonic() - started < READER_JOIN_S
    time.sleep(GRANDCHILD_SLEEP_S + 1 - (time.monotonic() - started))
    assert not survivor_marker.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to delete open files")
def test_access_log_still_held_by_a_dying_process_does_not_crash_the_run(
    workspace, data, monkeypatch
):
    # A killed job's processes close their handles a moment after the kill returns.
    with contextlib.ExitStack() as held:

        def run_and_leave_the_log_open(argv, workdir, env, limits):
            held.enter_context(open(env[LOG_ENV], "a", encoding="utf-8"))
            return RunResult("timeout", None, 0.1, "", "", False)

        monkeypatch.setattr(local, "run_process", run_and_leave_the_log_open)
        result = run_script(workspace, data, "pass\n")

    assert result.status == "timeout"
