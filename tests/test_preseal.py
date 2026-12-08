from pathlib import Path

import pandas as pd
import pytest

from skeptic.config import SplitSpec
from skeptic.preseal import preseal_warnings, split_warnings
from test_cases import CASES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TARGET = "y"
ROWS = 12


def frame(**columns) -> pd.DataFrame:
    """Distinct decimal features and an alternating target, plus ``columns``."""
    base = pd.DataFrame(
        {"x": [index * 0.25 for index in range(ROWS)], TARGET: [index % 2 for index in range(ROWS)]}
    )
    return base.assign(**columns)


DAYS = pd.date_range("2024-01-01", periods=ROWS, freq="D").strftime("%Y-%m-%d")
# Each customer appears on two rows, like a house sold twice.
CUSTOMERS = [f"C{index // 2:03d}" for index in range(ROWS)]


def test_a_date_column_suggests_a_time_split():
    [warning] = preseal_warnings(frame(date=DAYS), TARGET, SplitSpec())

    assert "'date'" in warning
    assert 'split.time_column = "date"' in warning


def test_a_date_column_used_by_the_split_gives_no_warning():
    assert preseal_warnings(frame(date=DAYS), TARGET, SplitSpec(time_column="date")) == []


def test_a_repeating_id_suggests_a_group_split():
    [warning] = preseal_warnings(frame(customer_id=CUSTOMERS), TARGET, SplitSpec())

    assert "'customer_id'" in warning
    assert 'split.group_column = "customer_id"' in warning


@pytest.mark.parametrize("name", ["customer_id", "userId", "userID", "id", "Order ID"])
def test_a_repeating_id_is_found_by_the_word_id_at_the_end_of_its_name(name):
    [warning] = preseal_warnings(frame(**{name: CUSTOMERS}), TARGET, SplitSpec())

    assert f'split.group_column = "{name}"' in warning


# Names that only end in the letters "id", as in the wine and loan datasets.
@pytest.mark.parametrize(
    ("name", "values"),
    [("citric acid", [0.1, 0.2] * (ROWS // 2)), ("paid", [0, 1] * (ROWS // 2))],
)
def test_a_name_that_only_ends_in_the_letters_id_is_not_a_group(name, values):
    assert preseal_warnings(frame(**{name: values}), TARGET, SplitSpec()) == []


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("month", ["may", "jun", "jul", "aug"] * (ROWS // 4)),
        ("day_of_week", ["mon", "tue", "wed", "thu"] * (ROWS // 4)),
    ],
)
def test_month_or_day_names_without_a_year_are_not_dates(name, values):
    assert preseal_warnings(frame(**{name: values}), TARGET, SplitSpec()) == []


def test_a_repeating_id_used_by_the_split_gives_no_warning():
    split = SplitSpec(group_column="customer_id")

    assert preseal_warnings(frame(customer_id=CUSTOMERS), TARGET, split) == []


def test_an_id_on_every_row_is_not_a_group():
    ids = [f"C{index:03d}" for index in range(ROWS)]

    assert preseal_warnings(frame(customer_id=ids), TARGET, SplitSpec()) == []


def test_rows_with_the_same_features_are_counted_whatever_their_target():
    data = frame()
    data.loc[[1, 2], "x"] = data.loc[0, "x"]  # three rows alike: two repeat the first

    [warning] = preseal_warnings(data, TARGET, SplitSpec())

    assert "2 rows (" in warning
    assert "same features" in warning


def test_repeated_rows_are_named_as_possible_copies_not_as_a_sure_leak():
    # Two Titanic passengers on one ticket can look alike and still be two people.
    data = frame()
    data.loc[1, "x"] = data.loc[0, "x"]

    [warning] = preseal_warnings(data, TARGET, SplitSpec())

    assert "if they are copies of one record" in warning


def test_rows_told_apart_only_by_an_id_still_count_as_the_same():
    data = frame(id=[f"row-{index}" for index in range(ROWS)])
    data.loc[1, "x"] = data.loc[0, "x"]

    [warning] = preseal_warnings(data, TARGET, SplitSpec())

    assert "1 row (" in warning


def test_a_few_repeated_rows_are_not_named():
    # Under 1%: as in the credit card dataset, where 56 of 30,000 customers look alike.
    rows = 200
    data = pd.DataFrame({"x": [index * 0.25 for index in range(rows)], TARGET: [0, 1] * 100})
    data.loc[1, "x"] = data.loc[0, "x"]

    assert preseal_warnings(data, TARGET, SplitSpec()) == []


def test_only_the_split_columns_call_for_an_answer():
    data = frame(date=DAYS)
    data.loc[1, "x"] = data.loc[0, "x"]

    assert len(preseal_warnings(data, TARGET, SplitSpec())) == 2
    [warning] = split_warnings(data, TARGET, SplitSpec())
    assert "split.time_column" in warning


def test_clean_data_gives_no_warning():
    assert preseal_warnings(frame(), TARGET, SplitSpec()) == []


@pytest.mark.parametrize(
    "case", [case for case in CASES if not case.cheat], ids=lambda case: case.name
)
def test_the_clean_cases_give_no_warning(case):
    assert preseal_warnings(case.data, TARGET, SplitSpec()) == []


@pytest.mark.parametrize(
    ("prefix", "setting"), [("5 ", "same features"), ("8 ", "split.time_column")]
)
def test_leaks_that_come_with_the_data_are_named_before_sealing(prefix, setting):
    case = next(case for case in CASES if case.name.startswith(prefix))

    [warning] = preseal_warnings(case.data, TARGET, SplitSpec())

    assert setting in warning


@pytest.mark.parametrize(
    ("dataset", "target"),
    [("external-heart/data/heart.csv", "target"), ("own-leaky-churn/data/churn.csv", "churned")],
)
def test_the_example_datasets_give_no_warning(dataset, target):
    data = pd.read_csv(EXAMPLES / dataset)

    assert preseal_warnings(data, target, SplitSpec()) == []
