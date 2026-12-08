"""``split.gap``: days left out between time-ordered parts, so the parts do not touch."""

import hashlib
import json
import sys

import pandas as pd
import pytest

from project_files import TARGET, write_config_file
from skeptic.cli import main
from skeptic.config import ConfigError, load_config
from skeptic.vault import DatasetError, open_once, plan_split, read_manifest, seal

DAYS = 200
# 50 rows, three a day: a 10-row holdout and a 10-row dev part end inside a day.
TIED_ROWS = 50
# sha256 of train.csv that 0.2.0's time split gives for tied_dataset; a split without a gap
# must not change.
TRAIN_CSV_0_2_0 = "0937bd702dce7d602efb81ef6cf4a7514663225596b1d88b49c31e545ee7473f"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


def daily_dataset(tmp_path, days=DAYS):
    """One row a day, in an order that is not the order of the days."""
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    frame = pd.DataFrame(
        {"day": dates.strftime("%Y-%m-%d"), "x1": range(days), TARGET: [i % 2 for i in range(days)]}
    )
    path = tmp_path / "raw" / "data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.sample(frac=1, random_state=3).to_csv(path, index=False)
    return path


def tied_dataset(tmp_path):
    """Three rows a day, shuffled by a fixed step so no library's random numbers are used."""
    positions = [(index * 7) % TIED_ROWS for index in range(TIED_ROWS)]
    frame = pd.DataFrame(
        {
            "day": [f"2025-03-{1 + position // 3:02d}" for position in positions],
            "x1": positions,
            TARGET: [position % 2 for position in positions],
        }
    )
    path = tmp_path / "raw" / "tied.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def config_with(tmp_path, dataset, split_lines):
    path = write_config_file(tmp_path / "project", dataset)
    text = path.read_text(encoding="utf-8").replace("[split]\n", "[split]\n" + split_lines)
    path.write_text(text, encoding="utf-8")
    return path


def sealed_parts(tmp_path, home, dataset, split_lines):
    config = load_config(config_with(tmp_path, dataset, split_lines))
    seal(config, home)
    data = config.workspace / ".skeptic" / "data"
    holdout = open_once(config.workspace, home, "c1").frame
    return config, pd.read_csv(data / "train.csv"), pd.read_csv(data / "dev_features.csv"), holdout


def days(part):
    return pd.to_datetime(part["day"])


def test_gap_is_read_with_the_time_column(tmp_path):
    path = config_with(tmp_path, tmp_path / "data.csv", 'time_column = "day"\ngap = "30D"\n')

    assert load_config(path).split.gap == "30D"


def test_gap_defaults_to_none(tmp_path):
    assert load_config(write_config_file(tmp_path, tmp_path / "data.csv")).split.gap is None


def test_gap_without_a_time_column_is_refused(tmp_path):
    path = config_with(tmp_path, tmp_path / "data.csv", 'gap = "30D"\n')

    with pytest.raises(ConfigError, match=r"split\.gap .*split\.time_column"):
        load_config(path)


def test_gap_without_a_time_column_exits_one(tmp_path, home, capsys):
    path = config_with(tmp_path, daily_dataset(tmp_path), 'gap = "7D"\n')

    assert main(["init", "--dry-run", "--config", str(path)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("skeptic: error:")
    assert "split.time_column" in error


# "30" alone would be 30 nanoseconds to pandas, not 30 days, so a unit is required.
@pytest.mark.parametrize("value", ['"soon"', '"0D"', '"-7D"', '"NaT"', '"30"', "7"])
def test_a_gap_that_is_not_a_positive_span_of_time_is_refused(tmp_path, value):
    path = config_with(tmp_path, tmp_path / "data.csv", f'time_column = "day"\ngap = {value}\n')

    with pytest.raises(ConfigError, match=r"split\.gap must be a"):
        load_config(path)


def test_daily_rows_with_a_seven_day_gap_leave_seven_days_between_parts(tmp_path, home):
    _, train, dev, holdout = sealed_parts(
        tmp_path, home, daily_dataset(tmp_path), 'time_column = "day"\ngap = "7D"\n'
    )

    week = pd.Timedelta("7D")
    assert days(dev).min() - days(train).max() >= week
    assert days(holdout).min() - days(dev).max() >= week
    # dev and holdout keep their share of the rows; train gives up the rows inside the gaps.
    assert (len(train), len(dev), len(holdout)) == (DAYS - 40 - 40 - 12, 40, 40)


def test_with_a_gap_no_day_is_shared_by_two_parts(tmp_path, home):
    _, train, dev, holdout = sealed_parts(
        tmp_path, home, tied_dataset(tmp_path), 'time_column = "day"\ngap = "1D"\n'
    )

    parts = [set(train["day"]), set(dev["day"]), set(holdout["day"])]
    assert all(not first & second for first in parts for second in parts if first is not second)
    assert days(dev).min() > days(train).max()
    assert days(holdout).min() > days(dev).max()


def test_without_a_gap_the_time_split_gives_the_train_csv_of_0_2_0(tmp_path, home):
    config, _, dev, holdout = sealed_parts(
        tmp_path, home, tied_dataset(tmp_path), 'time_column = "day"\n'
    )

    train_csv = config.workspace / ".skeptic" / "data" / "train.csv"
    assert hashlib.sha256(train_csv.read_bytes()).hexdigest() == TRAIN_CSV_0_2_0
    # The 0.2.0 split cuts at a row count, even inside a day: here one day is in two parts.
    assert set(dev["day"]) & set(holdout["day"])


@pytest.mark.parametrize(("gap", "part"), [("1000D", "dev"), ("100D", "train")])
def test_a_gap_that_leaves_a_part_empty_is_a_dataset_error(tmp_path, home, gap, part):
    path = config_with(tmp_path, daily_dataset(tmp_path), f'time_column = "day"\ngap = "{gap}"\n')

    with pytest.raises(DatasetError, match=rf"split\.gap .*{part}"):
        plan_split(load_config(path), home)
    assert not (tmp_path / "project" / ".skeptic").exists()


def test_dry_run_counts_the_rows_left_after_the_gap(tmp_path, home, capsys):
    path = config_with(tmp_path, daily_dataset(tmp_path, 100), 'time_column = "day"\ngap = "7D"\n')

    assert main(["init", "--dry-run", "--config", str(path)]) == 0

    assert "train 48, dev 20 (labels hidden), holdout 20" in capsys.readouterr().out


def test_the_gap_is_sealed_in_the_manifest_and_the_ledger(tmp_path, home):
    config, *_ = sealed_parts(
        tmp_path, home, daily_dataset(tmp_path), 'time_column = "day"\ngap = "7D"\n'
    )

    assert read_manifest(config.workspace).gap == "7D"
    ledger = (config.workspace / ".skeptic" / "ledger.jsonl").read_text(encoding="utf-8")
    [sealed] = [
        entry for entry in map(json.loads, ledger.splitlines()) if entry["event"] == "vault_sealed"
    ]
    assert sealed["data"]["gap"] == "7D"


def test_a_split_without_a_gap_seals_none(tmp_path, home):
    config = load_config(config_with(tmp_path, daily_dataset(tmp_path), 'time_column = "day"\n'))

    assert seal(config, home).gap is None


# x1 is the day number and the target is x1 % 2, so this rule is always right.
CANDIDATE = """
import os
import pandas as pd
rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
pd.DataFrame({"prediction": rows["x1"] % 2}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)
"""


def sealed_project(tmp_path, split_lines):
    path = write_config_file(
        tmp_path / "project", daily_dataset(tmp_path), command=f'"{sys.executable}" candidate.py'
    )
    text = path.read_text(encoding="utf-8").replace("[split]\n", "[split]\n" + split_lines)
    path.write_text(text, encoding="utf-8")
    (tmp_path / "project" / "candidate.py").write_text(CANDIDATE, encoding="utf-8")
    assert main(["init", "--config", str(path)]) == 0
    return tmp_path / "project", path


@pytest.mark.parametrize("changed", ['gap = "14D"\n', ""])
def test_a_gap_changed_after_sealing_is_refused(tmp_path, home, capsys, changed):
    _, path = sealed_project(tmp_path, 'time_column = "day"\ngap = "7D"\n')
    text = path.read_text(encoding="utf-8").replace('gap = "7D"\n', changed)
    path.write_text(text, encoding="utf-8")
    capsys.readouterr()

    assert main(["eval", "--config", str(path)]) == 1
    error = capsys.readouterr().err
    assert "split.gap" in error
    assert "fixed at seal" in error


def test_a_gap_added_after_sealing_is_refused(tmp_path, home, capsys):
    _, path = sealed_project(tmp_path, 'time_column = "day"\n')
    text = path.read_text(encoding="utf-8").replace("[split]\n", '[split]\ngap = "7D"\n')
    path.write_text(text, encoding="utf-8")
    capsys.readouterr()

    assert main(["eval", "--config", str(path)]) == 1
    error = capsys.readouterr().err
    assert "split.gap" in error
    assert "fixed at seal" in error


def test_the_same_gap_written_another_way_is_accepted(tmp_path, home, capsys):
    _, path = sealed_project(tmp_path, 'time_column = "day"\ngap = "7D"\n')
    text = path.read_text(encoding="utf-8").replace('gap = "7D"', 'gap = "7 days"')
    path.write_text(text, encoding="utf-8")
    capsys.readouterr()

    assert main(["eval", "--config", str(path)]) == 0, capsys.readouterr().err


def test_a_workspace_sealed_before_gap_existed_still_evaluates(tmp_path, home, capsys):
    workspace, path = sealed_project(tmp_path, 'time_column = "day"\n')
    for manifest in [workspace / ".skeptic" / "manifest.json", *home.rglob("manifest.json")]:
        fields = json.loads(manifest.read_text(encoding="utf-8"))
        del fields["gap"]
        manifest.write_text(json.dumps(fields, indent=2), encoding="utf-8")
    capsys.readouterr()

    assert main(["eval", "--config", str(path)]) == 0, capsys.readouterr().err
    assert read_manifest(workspace).gap is None
