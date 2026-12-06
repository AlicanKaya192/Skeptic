import json
import sys
from pathlib import Path

from project_files import write_config_file, write_dataset
from skeptic.cli import main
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
