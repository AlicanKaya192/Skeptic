import dataclasses

import pandas as pd
import pytest

from audit_cases import Honest, churn_data, context
from project_files import write_config_file
from skeptic.config import ConfigError, SplitSpec, load_config
from skeptic.detectors.leakage import LeakageDetector
from skeptic.vault import DatasetError, open_once, seal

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
