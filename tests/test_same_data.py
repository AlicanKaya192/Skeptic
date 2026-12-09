"""The same data sealed in two workspaces: the second look at its holdout rows shows."""

import dataclasses
import json

import pandas as pd
import pytest

from project_files import write_config_file, write_dataset
from skeptic.cli import main
from skeptic.config import load_config
from skeptic.vault import open_once, read_manifest, seal, seals_of_same_data
from skeptic.verify import same_data_findings


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SKEPTIC_HOME", str(home))
    return home


def sealed(tmp_path, home, name, dataset):
    config = load_config(write_config_file(tmp_path / name, dataset))
    return config, seal(config, home)


def reordered_copy(dataset, path):
    """The same rows and columns in another order, as a re-saved copy would have them."""
    frame = pd.read_csv(dataset)
    frame = frame.sample(frac=1, random_state=3)[list(reversed(frame.columns))]
    frame.to_csv(path, index=False)
    return path


def test_a_reordered_copy_of_sealed_data_is_recognized(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    _, first = sealed(tmp_path, home, "first", dataset)
    copy = reordered_copy(dataset, tmp_path / "raw" / "copy.csv")
    _, second = sealed(tmp_path, home, "second", copy)

    earlier = seals_of_same_data(home, second.dataset_fingerprint, exclude=second.project_id)

    assert second.dataset_fingerprint == first.dataset_fingerprint
    assert [seal.project_id for seal in earlier] == [first.project_id]
    assert earlier[0].holdout_opened is False


def test_other_data_is_not_taken_for_the_same(tmp_path, home):
    _, first = sealed(tmp_path, home, "first", write_dataset(tmp_path / "a" / "data.csv"))
    _, second = sealed(tmp_path, home, "second", write_dataset(tmp_path / "b" / "d.csv", 90))

    assert first.dataset_fingerprint != second.dataset_fingerprint
    assert seals_of_same_data(home, second.dataset_fingerprint, second.project_id) == []


def test_a_holdout_opened_on_the_same_data_blocks_the_other_verify(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    first, _ = sealed(tmp_path, home, "first", dataset)
    _, second = sealed(tmp_path, home, "second", dataset)
    open_once(first.workspace, home, "c1")

    findings = same_data_findings(home, second)

    assert [(f.code, f.severity) for f in findings] == [
        ("holdout_access.same_data_opened", "blocking")
    ]
    assert read_manifest(first.workspace).project_id in findings[0].evidence


def test_same_data_sealed_but_never_opened_is_a_warning(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    sealed(tmp_path, home, "first", dataset)
    _, second = sealed(tmp_path, home, "second", dataset)

    findings = same_data_findings(home, second)

    assert [(f.code, f.severity) for f in findings] == [
        ("holdout_access.same_data_sealed", "warning")
    ]


def test_a_project_alone_on_its_data_has_no_finding(tmp_path, home):
    _, manifest = sealed(tmp_path, home, "only", write_dataset(tmp_path / "raw" / "data.csv"))

    assert same_data_findings(home, manifest) == []


def test_a_manifest_sealed_before_the_fingerprint_has_no_finding(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    first, _ = sealed(tmp_path, home, "first", dataset)
    _, second = sealed(tmp_path, home, "second", dataset)
    open_once(first.workspace, home, "c1")
    older = dataclasses.replace(second, dataset_fingerprint=None)

    assert same_data_findings(home, older) == []


def test_an_old_manifest_without_the_field_still_loads(tmp_path, home):
    config, _ = sealed(tmp_path, home, "first", write_dataset(tmp_path / "raw" / "data.csv"))
    for path in (config.workspace / ".skeptic" / "manifest.json", *home.rglob("manifest.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["dataset_fingerprint"]
        path.write_text(json.dumps(record), encoding="utf-8")

    assert read_manifest(config.workspace).dataset_fingerprint is None


def test_dry_run_names_an_earlier_seal_and_its_opened_holdout(tmp_path, home, capsys):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    first, _ = sealed(tmp_path, home, "first", dataset)
    open_once(first.workspace, home, "c1")
    config_path = write_config_file(tmp_path / "second", dataset)

    assert main(["init", "--dry-run", "--config", str(config_path)]) == 0

    err = capsys.readouterr().err
    assert "this data was sealed before in 1 project" in err
    assert "its holdout was opened" in err
