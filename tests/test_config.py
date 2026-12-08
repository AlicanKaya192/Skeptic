import sys
from pathlib import Path

import pytest

from skeptic.config import ConfigError, load_config, skeptic_home

VALID_CONFIG = """
[data]
path = "../raw/data.csv"
target = "churned"

[split]
dev = 0.25
holdout = 0.15
seed = 7

[run]
command = "python train.py"
predictions = "out/predictions.csv"
timeout = 120
image = "python:3.13-slim"
requirements = "requirements.txt"

[eval]
metric = "roc_auc"
"""

MINIMAL_CONFIG = """
[data]
path = "../raw/data.csv"
target = "churned"

[run]
command = "python train.py"
predictions = "predictions.csv"

[eval]
metric = "accuracy"
"""


def write_config(directory: Path, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "skeptic.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_config_is_loaded(tmp_path):
    workspace = tmp_path / "project"

    config = load_config(write_config(workspace, VALID_CONFIG))

    assert config.workspace == workspace.resolve()
    assert config.dataset == (tmp_path / "raw" / "data.csv").resolve()
    assert config.target == "churned"
    assert (config.split.dev_fraction, config.split.holdout_fraction) == (0.25, 0.15)
    assert config.split.seed == 7
    assert config.run.command == "python train.py"
    assert config.run.predictions == workspace.resolve() / "out" / "predictions.csv"
    assert config.run.timeout_s == 120
    assert config.run.image == "python:3.13-slim"
    assert config.run.requirements == workspace.resolve() / "requirements.txt"
    assert config.metric == "roc_auc"


def test_split_section_is_optional(tmp_path):
    config = load_config(write_config(tmp_path / "project", MINIMAL_CONFIG))

    assert (config.split.dev_fraction, config.split.holdout_fraction) == (0.2, 0.2)
    assert config.split.seed is None
    assert config.run.timeout_s == 3600
    assert (config.run.image, config.run.requirements) == (None, None)


def test_unknown_metric_is_rejected_with_the_supported_names(tmp_path):
    text = MINIMAL_CONFIG.replace('"accuracy"', '"f1"')

    with pytest.raises(ConfigError, match=r"eval\.metric .*accuracy.*rmse"):
        load_config(write_config(tmp_path / "project", text))


@pytest.mark.parametrize("timeout", ["0", "-5", "nan"])
def test_run_timeout_must_be_a_positive_number(tmp_path, timeout):
    text = MINIMAL_CONFIG.replace("[eval]", f"timeout = {timeout}\n\n[eval]")

    with pytest.raises(ConfigError, match=r"run\.timeout"):
        load_config(write_config(tmp_path / "project", text))


def test_missing_required_key_names_the_key(tmp_path):
    text = MINIMAL_CONFIG.replace('target = "churned"\n', "")

    with pytest.raises(ConfigError, match=r"data\.target"):
        load_config(write_config(tmp_path, text))


def test_unknown_key_is_rejected(tmp_path):
    text = MINIMAL_CONFIG.replace('target = "churned"', 'target = "churned"\ntraget = "x"')

    with pytest.raises(ConfigError, match=r"data\.traget"):
        load_config(write_config(tmp_path, text))


def test_unknown_section_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="metrics"):
        load_config(write_config(tmp_path, MINIMAL_CONFIG + "\n[metrics]\nname = 'auc'\n"))


@pytest.mark.parametrize(
    ("dev", "holdout"),
    [(0.5, 0.5), (0.0, 0.2), (0.2, 0.0), (-0.1, 0.2), (0.2, 1.2)],
)
def test_split_fractions_must_leave_rows_for_every_part(tmp_path, dev, holdout):
    text = MINIMAL_CONFIG + f"\n[split]\ndev = {dev}\nholdout = {holdout}\n"

    with pytest.raises(ConfigError, match="split"):
        load_config(write_config(tmp_path, text))


def test_nan_split_fraction_is_rejected(tmp_path):
    text = MINIMAL_CONFIG + "\n[split]\ndev = nan\nholdout = 0.2\n"

    with pytest.raises(ConfigError, match="split"):
        load_config(write_config(tmp_path, text))


def test_negative_seed_is_rejected(tmp_path):
    text = MINIMAL_CONFIG + "\n[split]\nseed = -1\n"

    with pytest.raises(ConfigError, match=r"split\.seed"):
        load_config(write_config(tmp_path, text))


def test_wrong_value_type_is_rejected(tmp_path):
    text = MINIMAL_CONFIG.replace('target = "churned"', "target = 3")

    with pytest.raises(ConfigError, match=r"data\.target"):
        load_config(write_config(tmp_path, text))


def test_invalid_toml_is_reported_with_the_file(tmp_path):
    path = write_config(tmp_path, "[data\n")

    with pytest.raises(ConfigError, match=r"skeptic\.toml"):
        load_config(path)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "skeptic.toml")


def test_a_folder_given_as_the_config_is_named_as_a_folder(tmp_path):
    with pytest.raises(ConfigError, match=r"is a folder; give the path to skeptic\.toml"):
        load_config(tmp_path)


def test_home_comes_from_environment_variable(tmp_path):
    assert skeptic_home({"SKEPTIC_HOME": str(tmp_path)}) == tmp_path


@pytest.mark.skipif(sys.platform != "win32", reason="Windows location")
def test_home_defaults_to_local_app_data_on_windows(tmp_path):
    assert skeptic_home({"LOCALAPPDATA": str(tmp_path)}) == tmp_path / "skeptic"


@pytest.mark.skipif(sys.platform in ("win32", "darwin"), reason="XDG location")
def test_home_defaults_to_xdg_data_home_on_linux(tmp_path):
    assert skeptic_home({"XDG_DATA_HOME": str(tmp_path)}) == tmp_path / "skeptic"


def with_known_after(text: str, value: str) -> str:
    return text.replace('target = "churned"', f'target = "churned"\nknown_after = {value}')


def test_known_after_lists_no_column_by_default(tmp_path):
    config = load_config(write_config(tmp_path, MINIMAL_CONFIG))

    assert config.known_after == ()


def test_known_after_names_the_columns_recorded_after_the_outcome(tmp_path):
    text = with_known_after(MINIMAL_CONFIG, '["duration", "refund"]')

    config = load_config(write_config(tmp_path, text))

    assert config.known_after == ("duration", "refund")


@pytest.mark.parametrize("value", ['"duration"', '["duration", 3]'])
def test_known_after_must_be_a_list_of_column_names(tmp_path, value):
    text = with_known_after(MINIMAL_CONFIG, value)

    with pytest.raises(ConfigError, match=r"data\.known_after must be a list of column names"):
        load_config(write_config(tmp_path, text))


@pytest.mark.parametrize(
    ("column", "split"),
    [
        ("churned", ""),
        ("signup", 'time_column = "signup"'),
        ("customer", 'group_column = "customer"'),
    ],
)
def test_known_after_cannot_hold_the_target_or_a_split_column(tmp_path, column, split):
    text = with_known_after(MINIMAL_CONFIG, f'["{column}"]') + f"\n[split]\n{split}\n"

    with pytest.raises(ConfigError, match=rf"data\.known_after .*'{column}'"):
        load_config(write_config(tmp_path, text))
