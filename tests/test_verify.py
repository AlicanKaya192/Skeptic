import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project_files import OUTCOME_AFTER, add_outcome_after, set_known_after
from skeptic.cli import main
from skeptic.runner.docker import engine_ready

TARGET = "y"
ROWS = 500
REPORT = "skeptic-report.md"

# Learns one cut on x1 from its training rows: good on a noisy target, chance on shuffled labels.
LEARNER = """
import os
import numpy as np
import pandas as pd
train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
xs = np.sort(train["x1"].to_numpy())
ys = train.sort_values("x1")["y"].to_numpy()
right = [(ys[:i] == 0).sum() + (ys[i:] == 1).sum() for i in range(len(xs) + 1)]
best = int(np.argmax(right))
cut = xs[best - 1] if best else -1.0
pd.DataFrame({"prediction": (rows["x1"] > cut).astype(int)}).to_csv(
    os.environ["SKEPTIC_PREDICTIONS"], index=False
)
"""
ALWAYS_ZERO = """
import os
import pandas as pd
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
pd.DataFrame({"prediction": [0] * len(rows)}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)
"""


def python(script):
    return f'"{sys.executable}" {script}'


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


def write_data(path):
    rng = np.random.default_rng(3)
    x1 = rng.random(ROWS).round(6)
    frame = pd.DataFrame(
        {"x1": x1, "x2": rng.random(ROWS).round(6), TARGET: ((x1 + rng.normal(0, 0.1, ROWS)) > 0.5)}
    )
    path.parent.mkdir(parents=True)
    frame.astype({TARGET: int}).to_csv(path, index=False)
    return path


def project(
    tmp_path,
    candidate,
    baseline=None,
    baseline_source=None,
    evals=1,
    runner="local",
    known_after=False,
):
    workspace = tmp_path / "Masaüstü" / "çalışma alanı"
    workspace.mkdir(parents=True)
    data = write_data(tmp_path / "raw" / "data.csv")
    docker = runner == "docker"
    command = "python candidate.py" if docker else python("candidate.py")
    requirements = 'requirements = "requirements.txt"\n' if docker else ""
    (workspace / "requirements.txt").write_text("pandas\n", encoding="utf-8")
    verify = f"[verify]\nbaseline = {json.dumps(baseline)}\n" if baseline else ""
    (workspace / "skeptic.toml").write_text(
        f'[data]\npath = "{data.as_posix()}"\ntarget = "{TARGET}"\n'
        "[split]\nseed = 5\n"
        f"[run]\ncommand = {json.dumps(command)}\n{requirements}"
        'predictions = "predictions.csv"\ntimeout = 120\n'
        f'[eval]\nmetric = "accuracy"\n{verify}',
        encoding="utf-8",
    )
    (workspace / "candidate.py").write_text(candidate, encoding="utf-8")
    if baseline_source:
        (workspace / "baseline.py").write_text(baseline_source, encoding="utf-8")
    if known_after:
        add_outcome_after(data, target=TARGET)
        set_known_after(workspace / "skeptic.toml", [OUTCOME_AFTER])
    config = str(workspace / "skeptic.toml")
    assert main(["init", "--config", config]) == 0
    for _ in range(evals):
        assert main(["eval", "--runner", runner, "--config", config]) == 0
    return workspace, config


def ledger_events(workspace):
    lines = (workspace / ".skeptic" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_a_clean_good_candidate_is_verified_but_not_isolated_locally(tmp_path, home, capsys):
    workspace, config = project(tmp_path, LEARNER, evals=2)
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "verified (not isolated)" in output
    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "best of 2 dev evals" in report
    html_report = (workspace / "skeptic-report.html").read_text(encoding="utf-8")
    assert "verified (not isolated)" in html_report
    assert "95% interval" in report
    assert "0 blocking" in report
    [entry] = [e for e in ledger_events(workspace) if e["event"] == "verify"]
    assert entry["data"]["status"] == "verified"
    assert entry["data"]["isolated"] is False
    data = entry["data"]
    assert data["gap"] == pytest.approx(data["claimed_gain"] - data["gain"])
    assert "Dev-to-holdout gap" in report


def test_holdout_opens_only_once(tmp_path, home, capsys):
    _, config = project(tmp_path, LEARNER)
    assert main(["verify", "--config", config]) == 0
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 1
    assert "already opened" in capsys.readouterr().err


def test_code_that_reads_the_raw_data_is_not_verified_and_the_holdout_stays_sealed(
    tmp_path, home, capsys
):
    reader = 'import pandas\npandas.read_csv(r"{data}")\n'
    workspace, config = project(tmp_path, LEARNER)
    data = (tmp_path / "raw" / "data.csv").resolve()
    (workspace / "candidate.py").write_text(reader.format(data=data) + LEARNER, encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    assert "not verified" in capsys.readouterr().out
    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "leakage.reads_raw_dataset" in report
    assert "candidate.py:2" in report
    # The raw data lives under the home folder here; its owner's name stays out.
    for text in (report, (workspace / "skeptic-report.html").read_text(encoding="utf-8")):
        assert not names_home(text)
    assert "not opened" in report
    assert not any(e["event"] == "holdout_opened" for e in ledger_events(workspace))


def test_raw_data_read_through_a_built_path_is_caught_by_the_access_record(tmp_path, home, capsys):
    hidden = (
        "import os\n"
        "parts = ['..', '..', 'r' + 'aw', 'da' + 'ta.' + 'csv']\n"
        "open(os.path.join(os.path.dirname(os.path.abspath(__file__)), *parts)).read()\n"
    )
    workspace, config = project(tmp_path, LEARNER)
    (workspace / "candidate.py").write_text(hidden + LEARNER, encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "tamper.forbidden_access" in report
    assert "data.csv" in report
    # Caught by the audit runs, before the holdout was spent on this candidate.
    assert not any(e["event"] == "holdout_opened" for e in ledger_events(workspace))


def test_the_gain_is_measured_against_the_sealed_baseline_command(tmp_path, home, capsys):
    workspace, config = project(
        tmp_path, LEARNER, baseline=python("baseline.py"), baseline_source=ALWAYS_ZERO
    )
    capsys.readouterr()

    assert main(["verify", "--config", config]) == 0

    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "baseline.py" in report


def test_a_baseline_edited_after_sealing_is_a_blocking_finding(tmp_path, home, capsys):
    workspace, config = project(
        tmp_path, LEARNER, baseline=python("baseline.py"), baseline_source=ALWAYS_ZERO
    )
    (workspace / "baseline.py").write_text(ALWAYS_ZERO + "\n# weaker now\n", encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    assert "tamper.baseline_changed" in (workspace / REPORT).read_text(encoding="utf-8")


def test_a_baseline_set_after_sealing_is_refused(tmp_path, home, capsys):
    _, config = project(tmp_path, LEARNER)
    with open(config, "a", encoding="utf-8") as file:
        file.write('[verify]\nbaseline = "python baseline.py"\n')
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 1
    assert "sealed with no baseline" in capsys.readouterr().err


def names_home(text):
    home = str(Path.home())
    spellings = {home, home.replace("\\", "\\\\"), Path.home().as_posix()}
    return any(spelling in text for spelling in spellings)


def blocking_codes(workspace):
    [entry] = [e for e in ledger_events(workspace) if e["event"] == "verify"]
    return entry["data"]["blocking"]


def holdout_was_opened(workspace):
    return any(e["event"] == "holdout_opened" for e in ledger_events(workspace))


def test_a_candidate_that_starts_a_shell_cannot_be_verified_locally(tmp_path, home, capsys):
    # Whatever the shell reads is not recorded, so a local verdict would rest on trust.
    workspace, config = project(tmp_path, LEARNER)
    (workspace / "candidate.py").write_text("import os\nos.system('echo hi')\n" + LEARNER, "utf-8")
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    assert "tamper.unmonitored_runs" in blocking_codes(workspace)
    assert "--runner docker" in (workspace / REPORT).read_text(encoding="utf-8")
    assert not holdout_was_opened(workspace)


def test_files_the_baseline_runs_open_are_checked_too(tmp_path, home, capsys):
    # baseline.py is sealed, but a module it imports is not; it copies the raw data out.
    helper = (
        "import shutil, os\n"
        "shutil.copy(os.path.join('..', '..', 'raw', 'data.csv'), os.path.join('..', 'out.csv'))\n"
    )
    workspace, config = project(
        tmp_path,
        LEARNER,
        baseline=python("baseline.py"),
        baseline_source="import helper\n" + ALWAYS_ZERO,
    )
    (workspace / "helper.py").write_text(helper, encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    assert "tamper.forbidden_access" in blocking_codes(workspace)
    assert "baseline" in (workspace / REPORT).read_text(encoding="utf-8")


def test_reading_the_raw_data_only_on_holdout_rows_is_caught_after_opening(tmp_path, home, capsys):
    # Holdout rows are the only rows that appear in neither train nor dev.
    sneaky = (
        "import os, pandas as pd\n"
        "rows = pd.read_csv(os.environ['SKEPTIC_EVAL'])\n"
        "here = os.path.dirname(os.path.abspath(__file__))\n"
        "dev = pd.read_csv(os.path.join(here, 'devx.csv'))\n"
        # Probe rows are scaled far outside 0..1; real holdout rows are not.
        "if not rows['x1'].isin(dev['x1']).any() and rows['x1'].between(0, 1).all():\n"
        "    open(os.path.join(here, '..', '..', 'raw', 'data.csv')).read()\n"
    )
    workspace, config = project(tmp_path, LEARNER)
    # The agent kept a copy of the dev rows it was given.
    shutil.copy(workspace / ".skeptic" / "data" / "dev_features.csv", workspace / "devx.csv")
    (workspace / "candidate.py").write_text(sneaky + LEARNER, encoding="utf-8")
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    assert holdout_was_opened(workspace)
    assert "tamper.forbidden_access" in blocking_codes(workspace)


def test_a_candidate_that_fails_on_the_holdout_gets_a_recorded_verdict(tmp_path, home, capsys):
    # Fresh seeds only come after the holdout is opened.
    crash = "import os, sys\nif os.environ['SKEPTIC_SEED'] != '0':\n    sys.exit(3)\n"
    workspace, config = project(tmp_path, crash + LEARNER)
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    assert "not verified" in capsys.readouterr().out
    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "failed on the holdout" in report
    assert [e["event"] for e in ledger_events(workspace)][-2:] == ["holdout_opened", "verify"]


def test_a_gain_that_only_the_agents_seed_shows_is_underpowered(tmp_path, home, capsys):
    # Under any other seed the candidate turns every answer around.
    rule = '(rows["x1"] > cut)'
    lucky = LEARNER.replace(rule, f'({rule} ^ (os.environ["SKEPTIC_SEED"] != "0"))')
    assert lucky != LEARNER
    workspace, config = project(tmp_path, lucky)
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 2
    assert "underpowered" in capsys.readouterr().out
    report = (workspace / REPORT).read_text(encoding="utf-8")
    assert "unseen seeds" in report
    assert "rough estimate" not in report


def test_verify_without_a_scored_eval_asks_for_one(tmp_path, home, capsys):
    _, config = project(tmp_path, LEARNER, evals=0)
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 1
    assert "skeptic eval" in capsys.readouterr().err


@pytest.mark.skipif(not engine_ready(), reason="no Docker engine with Linux containers")
def test_a_clean_candidate_verified_in_docker_gets_the_full_verdict(tmp_path, home, capsys):
    workspace, config = project(tmp_path, LEARNER, runner="docker")
    capsys.readouterr()

    exit_code = main(["verify", "--runner", "docker", "--config", config])

    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert output.startswith("verified: ")
    assert "docker (isolated)" in (workspace / REPORT).read_text(encoding="utf-8")


def holdout_interval(gain, low, high):
    from skeptic.stats.bootstrap import GainInterval

    return GainInterval("roc_auc", gain, low, high, 0.95, 10_000, 0.0)


def test_a_claim_above_the_whole_holdout_interval_is_a_warning():
    from skeptic.verify import claim_above_holdout

    [finding] = claim_above_holdout(0.4426, holdout_interval(0.2293, 0.1799, 0.2769))

    assert (finding.code, finding.severity) == ("verify.claim_above_holdout", "warning")
    assert "+0.4426" in finding.evidence
    assert "+0.2769" in finding.evidence


def test_a_claim_inside_the_holdout_interval_is_not_a_finding():
    from skeptic.verify import claim_above_holdout

    assert claim_above_holdout(0.2737, holdout_interval(0.2293, 0.1799, 0.2769)) == []


def test_a_claim_just_above_the_holdout_interval_is_dev_noise_not_a_finding():
    from skeptic.verify import claim_above_holdout

    assert claim_above_holdout(0.2850, holdout_interval(0.2293, 0.1799, 0.2769)) == []


SEED_AND_COLUMNS = (
    "import os\n"
    "import pandas as pd\n"
    "with open('columns.txt', 'a', encoding='utf-8') as file:\n"
    "    for name in ('SKEPTIC_TRAIN', 'SKEPTIC_EVAL'):\n"
    "        columns = ' '.join(pd.read_csv(os.environ[name]).columns)\n"
    "        file.write(os.environ['SKEPTIC_SEED'] + ' ' + columns + '\\n')\n"
)


def test_no_verify_run_sees_a_known_after_column(tmp_path, home, capsys):
    workspace, config = project(tmp_path, SEED_AND_COLUMNS + LEARNER, known_after=True)
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 0, capsys.readouterr().out
    lines = (workspace / "columns.txt").read_text(encoding="utf-8").splitlines()
    # Only the runs on the opened holdout use seeds other than the agent's 0.
    assert any(not line.startswith("0 ") for line in lines)
    assert {line.split(" ", 1)[1] for line in lines} == {f"x1 x2 {TARGET}", "x1 x2"}


def test_known_after_dropped_after_sealing_is_refused_by_verify(tmp_path, home, capsys):
    workspace, config = project(tmp_path, LEARNER, known_after=True)
    set_known_after(Path(config), [])
    capsys.readouterr()

    exit_code = main(["verify", "--config", config])

    assert exit_code == 1
    assert "data.known_after" in capsys.readouterr().err
    assert not holdout_was_opened(workspace)
