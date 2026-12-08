"""A dataset in Parquet: read with pyarrow, from the optional skeptic-ml[parquet] extra."""


import pandas as pd
import pytest

from audit_cases import Honest, context
from project_files import write_config_file, write_dataset
from skeptic.cli import main
from skeptic.config import load_config
from skeptic.detectors.leakage import LeakageDetector
from skeptic.detectors.static_leakage import fit_on_eval_rows
from skeptic.vault import DatasetError, plan_split

INSTALL_HINT = 'pip install "skeptic-ml[parquet]"'


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


@pytest.fixture
def no_parquet_engine(monkeypatch):
    """``pd.read_parquet`` fails as pandas does when neither pyarrow nor fastparquet is there.

    Blocking the pyarrow import itself would also break ``pd.read_csv`` wherever pyarrow is
    installed, since pandas reads strings with it; only the Parquet reader is replaced here.
    """

    def read_parquet(*args, **kwargs):
        raise ImportError(
            "Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'. "
            "A suitable version of pyarrow or fastparquet is required for parquet support."
        )

    monkeypatch.setattr(pd, "read_parquet", read_parquet)


@pytest.fixture
def fake_reader(monkeypatch):
    """``pd.read_parquet`` that returns ``frames[path]``, for a venv without pyarrow."""
    frames, calls = {}, []

    def read_parquet(path, *args, **kwargs):
        calls.append(path)
        return frames[path].copy()

    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    return frames, calls


def parquet_project(tmp_path, frames):
    """A workspace whose data.path names a .parquet file holding the CSV dataset's rows."""
    csv = write_dataset(tmp_path / "raw" / "data.csv")
    parquet = csv.with_suffix(".parquet")
    parquet.write_bytes(b"PAR1")
    frames[parquet.resolve()] = pd.read_csv(csv)
    workspace = tmp_path / "project"
    return workspace, write_config_file(workspace, parquet)


def test_a_parquet_dataset_is_read_with_read_parquet(tmp_path, home, fake_reader):
    frames, calls = fake_reader
    _, config_path = parquet_project(tmp_path, frames)
    csv_config = load_config(write_config_file(tmp_path / "csv", tmp_path / "raw" / "data.csv"))

    parquet_plan = plan_split(load_config(config_path), home)

    assert calls == [(tmp_path / "raw" / "data.parquet").resolve()]
    assert parquet_plan.rows == plan_split(csv_config, home).rows


def test_the_suffix_is_matched_whatever_its_case(tmp_path, home, fake_reader):
    frames, calls = fake_reader
    upper = tmp_path / "raw" / "DATA.PARQUET"
    upper.parent.mkdir(parents=True)
    upper.write_bytes(b"PAR1")
    frames[upper.resolve()] = pd.read_csv(write_dataset(tmp_path / "raw" / "data.csv"))

    plan_split(load_config(write_config_file(tmp_path / "project", upper)), home)

    assert calls == [upper.resolve()]


def test_dry_run_and_init_read_parquet_and_give_the_agent_csv(tmp_path, home, fake_reader, capsys):
    frames, _ = fake_reader
    workspace, config_path = parquet_project(tmp_path, frames)

    assert main(["init", "--dry-run", "--config", str(config_path)]) == 0
    assert "train 60, dev 20 (labels hidden), holdout 20" in capsys.readouterr().out
    assert main(["init", "--config", str(config_path)]) == 0

    data = workspace / ".skeptic" / "data"
    assert sorted(path.name for path in data.iterdir()) == ["dev_features.csv", "train.csv"]
    assert len(pd.read_csv(data / "train.csv")) == 60
    assert list(pd.read_csv(data / "dev_features.csv").columns) == ["id", "x1"]


def test_without_pyarrow_init_exits_one_and_names_the_extra(
    tmp_path, home, no_parquet_engine, capsys
):
    workspace, config_path = parquet_project(tmp_path, {})

    exit_code = main(["init", "--dry-run", "--config", str(config_path)])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert error.startswith("skeptic: error:")
    assert INSTALL_HINT in error
    assert "Traceback" not in error
    assert not (workspace / ".skeptic").exists()


def test_without_pyarrow_the_vault_raises_a_dataset_error(tmp_path, home, no_parquet_engine):
    _, config_path = parquet_project(tmp_path, {})

    with pytest.raises(DatasetError, match=r"skeptic-ml\[parquet\]"):
        plan_split(load_config(config_path), home)


def test_parquet_and_csv_of_the_same_data_split_into_the_same_rows(tmp_path, home):
    pytest.importorskip("pyarrow")
    csv = write_dataset(tmp_path / "raw" / "data.csv")
    parquet = csv.with_suffix(".parquet")
    pd.read_csv(csv).to_parquet(parquet, index=False)

    from_csv = plan_split(load_config(write_config_file(tmp_path / "a", csv)), home)
    from_parquet = plan_split(load_config(write_config_file(tmp_path / "b", parquet)), home)

    assert from_parquet.rows == from_csv.rows
    pd.testing.assert_frame_equal(from_parquet.parts.train, from_csv.parts.train)


def test_a_damaged_parquet_file_is_a_dataset_error(tmp_path, home, capsys):
    pytest.importorskip("pyarrow")
    _, config_path = parquet_project(tmp_path, {})
    (tmp_path / "raw" / "data.parquet").write_bytes(b"not parquet at all")

    assert main(["init", "--dry-run", "--config", str(config_path)]) == 1
    assert "cannot read dataset" in capsys.readouterr().err


def test_code_that_opens_the_raw_parquet_dataset_is_blocking(tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    dataset = tmp_path / "data" / "x.parquet"
    sources = {"train.py": 'import pandas as pd\nfull = pd.read_parquet("../data/x.parquet")\n'}

    findings = LeakageDetector().check(
        context(Honest(), sources=sources, workspace=workspace, dataset=dataset)
    )

    [raw] = [finding for finding in findings if finding.code == "leakage.reads_raw_dataset"]
    assert (raw.severity, raw.location) == ("blocking", "train.py:2")


@pytest.mark.parametrize("reader", ["pd.read_parquet", "pq.read_table"])
def test_rows_read_from_parquet_are_traced_like_csv_rows(reader):
    source = (
        "import os\n"
        "import pandas as pd\n"
        "import pyarrow.parquet as pq\n"
        "from sklearn.preprocessing import StandardScaler\n"
        f'rows = {reader}(os.environ["SKEPTIC_EVAL"])\n'
        "scaler = StandardScaler().fit(rows)\n"
    )

    [finding] = fit_on_eval_rows({"solution.py": source}, None)

    assert finding.code == "leakage.fit_on_eval_rows"
    assert finding.location == "solution.py:6"


def test_a_parquet_time_column_in_utc_splits_like_the_same_times_without_a_zone(
    tmp_path, home, fake_reader, capsys
):
    frames, _ = fake_reader
    _, config_path = parquet_project(tmp_path, frames)
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(text.replace("[split]\n", '[split]\ntime_column = "at"\n'), "utf-8")
    [parquet] = frames
    times = pd.date_range("2025-01-01", periods=len(frames[parquet]), freq="h", unit="ns")
    naive = frames[parquet].assign(at=times).sample(frac=1, random_state=3)
    in_utc = naive.assign(at=naive["at"].dt.tz_localize("UTC"))
    # The type pyarrow gives a Parquet timestamp column stored in UTC.
    assert str(in_utc["at"].dtype) == "datetime64[ns, UTC]"

    frames[parquet] = naive
    from_naive = plan_split(load_config(config_path), home)
    frames[parquet] = in_utc
    from_utc = plan_split(load_config(config_path), home)

    assert from_utc.parts.holdout.index.equals(from_naive.parts.holdout.index)
    assert from_utc.parts.dev.index.equals(from_naive.parts.dev.index)
    assert main(["init", "--dry-run", "--config", str(config_path)]) == 0
    assert "train 60, dev 20 (labels hidden), holdout 20" in capsys.readouterr().out


class ArrowNotImplementedError(NotImplementedError):
    """Stands in for pyarrow's error for a Parquet feature it cannot read."""


def test_a_parquet_file_pyarrow_cannot_read_is_a_dataset_error(tmp_path, home, monkeypatch, capsys):
    _, config_path = parquet_project(tmp_path, {})

    def read_parquet(path, *args, **kwargs):
        raise ArrowNotImplementedError("Not implemented type for Arrow list to pandas: map")

    monkeypatch.setattr(pd, "read_parquet", read_parquet)

    with pytest.raises(DatasetError, match=r"cannot read dataset .*Not implemented type"):
        plan_split(load_config(config_path), home)
    assert main(["init", "--dry-run", "--config", str(config_path)]) == 1
    assert "Traceback" not in capsys.readouterr().err
