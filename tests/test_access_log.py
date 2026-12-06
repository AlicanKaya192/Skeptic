import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from project_files import write_config_file, write_dataset
from skeptic.cli import main
from skeptic.runner._access import read_log
from skeptic.runner.base import CommandSpec, Limits, SplitView
from skeptic.runner.local import LocalRunner

QUICK = Limits(timeout_s=60)


def run_local(tmp_path, body, command=None):
    workspace = tmp_path / "çalışma alanı"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "candidate.py").write_text(body, encoding="utf-8")
    rows = tmp_path / "rows"
    rows.mkdir(exist_ok=True)
    (rows / "train.csv").write_text("x,y\n1,0\n", encoding="utf-8")
    (rows / "eval.csv").write_text("x\n2\n", encoding="utf-8")
    spec = CommandSpec(
        command or f'"{sys.executable}" candidate.py', workspace, workspace / "p.csv"
    )
    split = SplitView(train=rows / "train.csv", features=rows / "eval.csv")
    return LocalRunner().run(spec, split, seed=0, limits=QUICK)


def test_files_opened_through_a_built_path_are_recorded(tmp_path):
    secret = tmp_path / "raw" / "data.csv"
    secret.parent.mkdir()
    secret.write_text("id,y\n", encoding="utf-8")
    parts = [str(part) for part in secret.parts]
    body = f"import os\nopen(os.path.join(*{parts!r})).read()\n"

    result = run_local(tmp_path, body)

    assert result.access.monitored is True
    assert any(Path(path) == secret for path in result.access.opened)


def test_python_children_of_the_candidate_are_recorded_too(tmp_path):
    secret = tmp_path / "hidden.txt"
    secret.write_text("x", encoding="utf-8")
    child = f"open({str(secret)!r}).read()"
    body = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {child!r}])\n"

    result = run_local(tmp_path, body)

    assert any(Path(path) == secret for path in result.access.opened)


def test_a_run_without_python_is_not_monitored(tmp_path):
    result = run_local(tmp_path, "", command=f'"{sys.executable}" -S candidate.py')

    assert result.access.monitored is False


def test_the_hook_runs_without_printing_an_error(tmp_path):
    result = run_local(tmp_path, "print('done')\n")

    assert result.access.monitored is True
    assert "sitecustomize" not in result.stderr


def test_a_shell_started_by_the_candidate_makes_the_run_unmonitored(tmp_path):
    # The shell could read any file, and nothing records what it opens. It also starts
    # a Python that writes its own start line, so counting children alone would pass.
    body = f"import os\nos.system({sys.executable + ' -c pass'!r})\n"

    result = run_local(tmp_path, body)

    assert result.access.monitored is False


def test_a_python_child_that_skips_the_hook_makes_the_run_unmonitored(tmp_path):
    body = "import subprocess, sys\nsubprocess.run([sys.executable, '-I', '-c', 'pass'])\n"

    assert run_local(tmp_path, body).access.monitored is False


def test_a_hookless_child_cannot_borrow_the_start_line_of_its_own_child(tmp_path):
    # The -S child starts a hooked grandchild, whose start line would make the count add up.
    child = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'pass'])"
    body = f"import subprocess, sys\nsubprocess.run([sys.executable, '-S', '-c', {child!r}])\n"

    assert run_local(tmp_path, body).access.monitored is False


def test_another_program_named_python_makes_the_run_unmonitored(tmp_path):
    shell = os.environ.get("COMSPEC") or shutil.which("sh")
    fake = tmp_path / "bin" / ("python.exe" if os.name == "nt" else "python")
    fake.parent.mkdir()
    shutil.copy(shell, fake)
    # The shell also starts a real, hooked Python, so the start lines add up.
    if os.name == "nt":
        line = f'"{fake}" /s /c ""{sys.executable}" -c pass & echo hi"'
    else:
        line = [str(fake), "-c", f"'{sys.executable}' -c pass; echo hi"]
    body = f"import subprocess\nsubprocess.run({line!r})\n"

    assert run_local(tmp_path, body).access.monitored is False


def test_a_python_child_given_an_environment_without_the_hook_is_unmonitored(tmp_path):
    # The child puts PYTHONPATH back for a grandchild, whose start line fills the count.
    child = (
        "import os, subprocess, sys; os.environ['PYTHONPATH'] = sys.argv[1]; "
        "subprocess.run([sys.executable, '-c', 'pass'])"
    )
    body = (
        "import os, subprocess, sys\n"
        "env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}\n"
        f"subprocess.run([sys.executable, '-c', {child!r}, os.environ['PYTHONPATH']], env=env)\n"
    )

    assert run_local(tmp_path, body).access.monitored is False


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows process API")
def test_a_program_started_through_the_low_level_windows_api_is_counted(tmp_path):
    # This event names no program, so only the missing start line can show it.
    body = (
        "import _winapi, subprocess\n"
        "info = subprocess.STARTUPINFO()\n"
        "h, _, _, _ = _winapi.CreateProcess(\n"
        "    None, 'cmd /c echo hi', None, None, False, 0, None, None, info\n"
        ")\n"
        "_winapi.WaitForSingleObject(h, 10000)\n"
    )

    assert run_local(tmp_path, body).access.monitored is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own version query")
def test_the_version_query_pythons_platform_module_runs_keeps_the_run_monitored(tmp_path):
    # Python 3.11 runs it on import of pandas; later versions when WMI is unavailable.
    body = "import platform\nprint(platform._syscmd_ver()[2])\n"

    result = run_local(tmp_path, body)

    assert result.stdout.strip()
    assert result.access.monitored is True


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows shell")
def test_any_other_shell_command_still_makes_the_run_unmonitored(tmp_path):
    body = "import subprocess\nsubprocess.run('ver & type nul', shell=True)\n"

    assert run_local(tmp_path, body).access.monitored is False


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows shell")
def test_a_version_query_through_a_shell_the_candidate_chose_is_unmonitored(tmp_path):
    fake = tmp_path / "bin" / "cmd.exe"
    fake.parent.mkdir()
    shutil.copy(os.environ["COMSPEC"], fake)
    body = (
        "import os, subprocess\n"
        f"os.environ['COMSPEC'] = {str(fake)!r}\n"
        "subprocess.run('ver', shell=True)\n"
    )

    assert run_local(tmp_path, body).access.monitored is False


def test_a_python_child_given_a_copy_of_the_environment_stays_monitored(tmp_path):
    body = (
        "import os, subprocess, sys\n"
        "subprocess.run([sys.executable, '-X', 'utf8', '-c', 'pass'], env=dict(os.environ))\n"
    )

    assert run_local(tmp_path, body).access.monitored is True


def test_python_children_that_load_the_hook_keep_the_run_monitored(tmp_path):
    body = (
        "import subprocess, sys\n"
        "for _ in range(2):\n"
        "    subprocess.run([sys.executable, '-c', 'pass'])\n"
    )

    assert run_local(tmp_path, body).access.monitored is True


def test_multiprocessing_workers_keep_the_run_monitored(tmp_path):
    body = (
        "import multiprocessing\n"
        "def work(_):\n"
        "    return 1\n"
        "if __name__ == '__main__':\n"
        "    with multiprocessing.get_context('spawn').Pool(2) as pool:\n"
        "        print(sum(pool.map(work, range(4))))\n"
    )

    result = run_local(tmp_path, body)

    assert result.stdout.strip() == "4", result.stderr
    assert result.access.monitored is True


def write_log(tmp_path, *lines):
    path = tmp_path / "access.log"
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return read_log(path)


def test_one_child_reported_by_two_events_is_still_monitored(tmp_path):
    # Python 3.13+ on Linux: subprocess.Popen, then os.posix_spawn, for the same child.
    access = write_log(
        tmp_path,
        "start\t10",
        "exec\tsubprocess.Popen\t/usr/bin/python3\tok",
        "exec\tos.posix_spawn\t/usr/bin/python3\tok",
        "start\t11",
    )

    assert access.monitored is True


def test_a_pool_worker_killed_before_python_started_is_not_held_against_the_run(tmp_path):
    # Two workers were started; the pool shut down before the second wrote its start line.
    access = write_log(
        tmp_path,
        "start\t10",
        "exec\t_winapi.CreateProcess\tC:/Python/python.exe\tok",
        "exec\t_winapi.CreateProcess\tC:/Python/python.exe\tok",
        "start\t11",
    )

    assert access.monitored is True


def test_users_own_sitecustomize_still_runs(tmp_path, monkeypatch):
    own = tmp_path / "own"
    own.mkdir()
    (own / "sitecustomize.py").write_text("import os\nos.environ['OWN_HOOK'] = '1'\n", "utf-8")
    monkeypatch.setenv("PYTHONPATH", str(own))

    result = run_local(tmp_path, "import os\nprint(os.environ.get('OWN_HOOK'))\n")

    assert result.stdout.strip() == "1"
    assert result.access.monitored is True


def test_eval_that_reads_the_raw_dataset_records_the_violation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SKEPTIC_HOME", str(tmp_path / "home"))
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    workspace = tmp_path / "project"
    parts = [str(part) for part in dataset.parts]
    body = (
        "import os\nimport pandas as pd\n"
        f"pd.read_csv(os.path.join(*{parts!r}))\n"
        "rows = pd.read_csv(os.environ['SKEPTIC_EVAL'])\n"
        "pd.DataFrame({'prediction': [0] * len(rows)})"
        ".to_csv(os.environ['SKEPTIC_PREDICTIONS'], index=False)\n"
    )
    config = write_config_file(workspace, dataset, command=f'"{sys.executable}" candidate.py')
    (workspace / "candidate.py").write_text(body, encoding="utf-8")
    assert main(["init", "--config", str(config)]) == 0
    capsys.readouterr()

    assert main(["eval", "--config", str(config)]) == 0

    assert "opened files it must not read" in capsys.readouterr().err
    lines = (workspace / ".skeptic" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[-1])["data"]
    assert entry["access_monitored"] is True
    assert [Path(path) for path in entry["forbidden_access"]] == [dataset.resolve()]
