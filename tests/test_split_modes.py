import dataclasses

import pandas as pd
import pytest

from audit_cases import Honest, churn_data, context
from project_files import write_config_file
from skeptic.cli import main
from skeptic.config import ConfigError, SplitSpec, load_config
from skeptic.detectors.leakage import LeakageDetector
from skeptic.vault import DatasetError, open_once, plan_split, seal

TARGET = "churned"
ROWS = 200


def dataset_with(tmp_path, **columns):
    frame = pd.DataFrame(
        {"x1": [index / ROWS for index in range(ROWS)], TARGET: [i % 2 for i in range(ROWS)]}
    )
    for name, values in columns.items():
        frame[name] = values
    path = tmp_path / "raw" / "data.csv"
    path.parent.mkdir(exist_ok=True)
    frame.sample(frac=1, random_state=3).to_csv(path, index=False)
    return path


def sealed(tmp_path, dataset, **split):
    config = load_config(write_config_file(tmp_path / "project", dataset))
    config = dataclasses.replace(config, split=dataclasses.replace(config.split, **split))
    seal(config, tmp_path / "home")
    data = config.workspace / ".skeptic" / "data"
    holdout = open_once(config.workspace, tmp_path / "home", "c1").frame
    return pd.read_csv(data / "train.csv"), pd.read_csv(data / "dev_features.csv"), holdout


def test_time_split_puts_the_latest_rows_in_holdout_and_the_earliest_in_train(tmp_path):
    days = pd.date_range("2025-01-01", periods=ROWS, freq="D").strftime("%Y-%m-%d")
    dataset = dataset_with(tmp_path, day=list(days))

    train, dev, holdout = sealed(tmp_path, dataset, time_column="day")

    assert train["day"].max() < dev["day"].min()
    assert dev["day"].max() < holdout["day"].min()
    assert (len(train), len(dev), len(holdout)) == (120, 40, 40)


def test_group_split_keeps_each_group_in_one_part(tmp_path):
    # Groups of 7 rows: a 40-row holdout cannot end on a group boundary by luck.
    dataset = dataset_with(tmp_path, customer_id=[f"c{index // 7}" for index in range(ROWS)])

    train, dev, holdout = sealed(tmp_path, dataset, group_column="customer_id")

    parts = [set(train["customer_id"]), set(dev["customer_id"]), set(holdout["customer_id"])]
    assert all(not first & second for first in parts for second in parts if first is not second)
    assert len(train) + len(dev) + len(holdout) == ROWS


def test_time_and_group_together_are_refused(tmp_path):
    path = write_config_file(tmp_path / "project", tmp_path / "data.csv")
    text = path.read_text(encoding="utf-8").replace(
        "[split]\n", '[split]\ntime_column = "day"\ngroup_column = "customer_id"\n'
    )
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="time_column or group_column"):
        load_config(path)


def test_missing_split_column_is_reported(tmp_path):
    dataset = dataset_with(tmp_path)

    with pytest.raises(DatasetError, match="'day'"):
        sealed(tmp_path, dataset, time_column="day")


def test_split_spec_defaults_to_a_random_split():
    assert (SplitSpec().time_column, SplitSpec().group_column) == (None, None)


def with_column(data, name, make):
    for part in data.values():
        part[name] = make(len(part))
    return data


def test_unused_date_column_is_a_warning():
    data = with_column(
        churn_data(), "signup", lambda n: pd.date_range("2024-01-01", periods=n).astype(str)
    )

    findings = LeakageDetector().check(context(Honest(), data))

    assert ("leakage.time_column_not_used", "warning") in {(f.code, f.severity) for f in findings}


def test_unused_repeating_id_column_is_a_warning():
    data = with_column(churn_data(), "customer_id", lambda n: [f"c{i // 3}" for i in range(n)])

    findings = LeakageDetector().check(context(Honest(), data))

    assert ("leakage.group_column_not_used", "warning") in {(f.code, f.severity) for f in findings}


def test_columns_named_in_the_split_raise_no_warning():
    data = with_column(
        churn_data(), "signup", lambda n: pd.date_range("2024-01-01", periods=n).astype(str)
    )
    ledger = [{"event": "vault_sealed", "data": {"time_column": "signup"}}]

    findings = LeakageDetector().check(context(Honest(), data, ledger=ledger))

    assert "leakage.time_column_not_used" not in {finding.code for finding in findings}


def time_plan(tmp_path, values):
    config = load_config(
        write_config_file(tmp_path / "project", dataset_with(tmp_path, day=values))
    )
    config = dataclasses.replace(config, split=dataclasses.replace(config.split, time_column="day"))
    return plan_split(config, tmp_path / "home")


def test_times_with_a_zone_are_split_in_utc(tmp_path):
    # Midnight in Istanbul is 21:00 UTC the day before, so the order is the same.
    days = pd.date_range("2025-01-01", periods=ROWS, freq="D")
    istanbul = list(days.strftime("%Y-%m-%dT%H:%M:%S+03:00"))

    plan = time_plan(tmp_path, istanbul)

    holdout = pd.to_datetime(plan.parts.holdout["day"], utc=True)
    train = pd.to_datetime(plan.parts.train["day"], utc=True)
    assert train.max() < holdout.min()
    assert plan.rows == {"train": 120, "dev": 40, "holdout": 40}


def test_times_with_different_offsets_are_split_in_utc(tmp_path):
    # A summer time change gives two offsets; each value still names one moment.
    days = pd.date_range("2025-03-01", periods=ROWS, freq="D", tz="Europe/Berlin")
    berlin = [day.isoformat() for day in days]
    assert {value[-6:] for value in berlin} == {"+01:00", "+02:00"}

    plan = time_plan(tmp_path, berlin)

    holdout = pd.to_datetime(plan.parts.holdout["day"], utc=True)
    train = pd.to_datetime(plan.parts.train["day"], utc=True)
    assert train.max() < holdout.min()
    assert plan.rows == {"train": 120, "dev": 40, "holdout": 40}


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (["2025-01-01"] * (ROWS - 1) + ["2025-01-02T00:00:00+03:00"], "one kind of time"),
        (["2025-01-01T00:00:00"] * (ROWS - 1) + ["2025-01-02T00:00:00Z"], "one kind of time"),
        (["2025-01-01"] * (ROWS - 1) + ["next tuesday"], "one kind of time"),
        (["2025-01-01"] * (ROWS - 1) + [None], "1 row has no time"),
    ],
    ids=["zone-and-no-zone", "iso-zone-and-no-zone", "not-a-time", "empty"],
)
def test_a_time_column_that_cannot_order_the_rows_is_a_dataset_error(tmp_path, values, message):
    with pytest.raises(DatasetError, match=rf"time column 'day'.*{message}"):
        time_plan(tmp_path, values)


def test_a_mixed_time_column_exits_one_before_anything_is_sealed(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SKEPTIC_HOME", str(tmp_path / "home"))
    values = ["2025-01-01"] * (ROWS - 1) + ["2025-01-02T00:00:00+03:00"]
    path = write_config_file(tmp_path / "project", dataset_with(tmp_path, day=values))
    text = path.read_text(encoding="utf-8").replace("[split]\n", '[split]\ntime_column = "day"\n')
    path.write_text(text, encoding="utf-8")

    assert main(["init", "--config", str(path)]) == 1

    error = capsys.readouterr().err
    assert error.startswith("skeptic: error:")
    assert "time column 'day'" in error
    # pandas' advice on its own arguments means nothing to a Skeptic user.
    assert "format=" not in error
    assert "Traceback" not in error
    assert not (tmp_path / "project" / ".skeptic").exists()
    assert not (tmp_path / "home").exists()
