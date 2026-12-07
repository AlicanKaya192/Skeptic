import dataclasses
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from project_files import (
    OUTCOME_AFTER,
    ROWS,
    TARGET,
    add_outcome_after,
    write_config_file,
    write_dataset,
)
from skeptic.config import ConfigError, load_config
from skeptic.ledger import Ledger
from skeptic.vault import (
    AlreadySealedError,
    DatasetError,
    HoldoutAlreadyOpened,
    NotSealedError,
    UnsafeLocationError,
    VaultIntegrityError,
    open_once,
    project_ledger,
    read_manifest,
    seal,
)


def write_config(workspace: Path, dataset: Path, seed: int | None = 7):
    return load_config(write_config_file(workspace, dataset, seed))


@pytest.fixture
def home(tmp_path):
    return tmp_path / "home"


@pytest.fixture
def config(tmp_path):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    return write_config(tmp_path / "project", dataset)


def workspace_csv(config, name):
    return pd.read_csv(config.workspace / ".skeptic" / "data" / name)


def holdout_encrypted_file(home):
    return next(home.rglob("holdout.enc"))


def test_seal_gives_the_agent_train_rows_and_unlabelled_dev_rows(config, home):
    manifest = seal(config, home)

    train = workspace_csv(config, "train.csv")
    dev = workspace_csv(config, "dev_features.csv")
    assert TARGET in train.columns
    assert TARGET not in dev.columns
    assert manifest.rows == {"train": 60, "dev": 20, "holdout": 20}
    assert (len(train), len(dev)) == (60, 20)


def test_splits_are_disjoint_and_cover_the_dataset(config, home):
    seal(config, home)

    train_ids = set(workspace_csv(config, "train.csv")["id"])
    dev_ids = set(workspace_csv(config, "dev_features.csv")["id"])
    holdout_ids = set(open_once(config.workspace, home, "c1").frame["id"])

    assert train_ids.isdisjoint(dev_ids)
    assert train_ids.isdisjoint(holdout_ids)
    assert dev_ids.isdisjoint(holdout_ids)
    assert len(train_ids | dev_ids | holdout_ids) == ROWS


def test_holdout_opens_only_once_and_ledger_records_one_opening(config, home):
    seal(config, home)
    open_once(config.workspace, home, "c1")

    with pytest.raises(HoldoutAlreadyOpened):
        open_once(config.workspace, home, "c2")

    ledger = project_ledger(config.workspace, home)
    events = [
        json.loads(line)["event"] for line in ledger.path.read_text(encoding="utf-8").splitlines()
    ]
    assert events.count("holdout_opened") == 1
    assert ledger.verify_chain() is True


def test_opened_holdout_contains_features_and_target(config, home):
    seal(config, home)

    holdout = open_once(config.workspace, home, "c1")

    assert holdout.target == TARGET
    assert list(holdout.frame.columns) == ["id", "x1", TARGET]
    assert len(holdout.frame) == 20


def test_workspace_holds_no_holdout_rows_and_no_keys(config, home):
    seal(config, home)
    holdout_ids = list(open_once(config.workspace, home, "c1").frame["id"])
    keys = json.loads(next(home.rglob("keys.json")).read_text(encoding="utf-8"))

    secrets = [row_id.encode() for row_id in holdout_ids]
    for hex_key in keys.values():
        secrets += [hex_key.encode(), bytes.fromhex(hex_key)]
    workspace_files = [path for path in config.workspace.rglob("*") if path.is_file()]

    assert workspace_files
    for path in workspace_files:
        content = path.read_bytes()
        leaked = [secret for secret in secrets if secret in content]
        assert not leaked, f"{path} contains holdout rows or key material"


def test_seal_records_an_intact_ledger_entry(config, home):
    manifest = seal(config, home)

    ledger = project_ledger(config.workspace, home)
    entry = json.loads(ledger.path.read_text(encoding="utf-8").splitlines()[0])
    assert entry["event"] == "vault_sealed"
    assert entry["data"]["project_id"] == manifest.project_id
    assert ledger.verify_chain() is True


def test_manifest_is_saved_in_the_workspace(config, home):
    manifest = seal(config, home)

    assert read_manifest(config.workspace) == manifest


def test_dataset_inside_the_workspace_is_rejected_without_writing(tmp_path, home):
    workspace = tmp_path / "project"
    dataset = write_dataset(workspace / "data" / "data.csv")
    config = write_config(workspace, dataset)

    with pytest.raises(UnsafeLocationError, match="outside"):
        seal(config, home)

    assert not (workspace / ".skeptic").exists()
    assert not home.exists()


def test_home_inside_the_workspace_is_rejected(config):
    with pytest.raises(UnsafeLocationError):
        seal(config, config.workspace / "secrets")


def test_manifest_project_id_cannot_point_outside_the_home(config, home):
    seal(config, home)
    manifest_path = config.workspace / ".skeptic" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["project_id"] = "../../elsewhere"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(VaultIntegrityError):
        open_once(config.workspace, home, "c1")


def edit_manifest(workspace: Path, **changes) -> None:
    path = workspace / ".skeptic" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(changes)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_deleting_the_skeptic_folder_does_not_allow_a_new_split(config, home):
    seal(config, home)
    open_once(config.workspace, home, "c1")
    shutil.rmtree(config.workspace / ".skeptic")

    with pytest.raises(AlreadySealedError):
        seal(config, home)


def test_edited_manifest_target_is_rejected(config, home):
    seal(config, home)
    edit_manifest(config.workspace, target="x1")

    with pytest.raises(VaultIntegrityError):
        open_once(config.workspace, home, "c1")


def test_manifest_cannot_point_to_another_project(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    first = write_config(tmp_path / "first", dataset)
    second = write_config(tmp_path / "second", dataset)
    seal(first, home)
    other = seal(second, home)
    edit_manifest(first.workspace, project_id=other.project_id)

    with pytest.raises(VaultIntegrityError):
        open_once(first.workspace, home, "c1")
    assert len(open_once(second.workspace, home, "c1").frame) == 20


def test_failed_ledger_write_leaves_the_holdout_unopened(config, home, monkeypatch):
    seal(config, home)
    ledger_path = config.workspace / ".skeptic" / "ledger.jsonl"

    def failing_write(self, *_):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(Ledger, "_append_unlocked", failing_write)
        with pytest.raises(OSError):
            open_once(config.workspace, home, "c1")

    open_once(config.workspace, home, "c1")
    events = [json.loads(line)["event"] for line in ledger_path.read_text("utf-8").splitlines()]
    assert events.count("holdout_opened") == 1


@pytest.mark.parametrize("damage", ["empty", "missing"])
def test_damaged_holdout_file_raises_integrity_error(config, home, damage):
    seal(config, home)
    encrypted = holdout_encrypted_file(home)
    if damage == "empty":
        encrypted.write_bytes(b"")
    else:
        encrypted.rename(encrypted.with_name("holdout.moved"))

    with pytest.raises(VaultIntegrityError):
        open_once(config.workspace, home, "c1")


def test_second_seal_is_rejected(config, home):
    seal(config, home)

    with pytest.raises(AlreadySealedError):
        seal(config, home)


def test_tampered_holdout_raises_and_does_not_count_as_opened(config, home):
    seal(config, home)
    encrypted = holdout_encrypted_file(home)
    original = encrypted.read_bytes()
    encrypted.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))

    with pytest.raises(VaultIntegrityError):
        open_once(config.workspace, home, "c1")

    encrypted.write_bytes(original)
    assert len(open_once(config.workspace, home, "c1").frame) == 20


def test_same_seed_gives_the_same_split(tmp_path):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    first = write_config(tmp_path / "first", dataset, seed=3)
    second = write_config(tmp_path / "second", dataset, seed=3)

    seal(first, tmp_path / "home")
    seal(second, tmp_path / "home")

    assert workspace_csv(first, "train.csv").equals(workspace_csv(second, "train.csv"))


def test_unset_seed_is_drawn_and_recorded(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    config = write_config(tmp_path / "project", dataset, seed=None)

    manifest = seal(config, home)

    assert isinstance(manifest.seed, int)


def test_missing_target_column_is_rejected(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv")
    pd.read_csv(dataset).drop(columns=[TARGET]).to_csv(dataset, index=False)
    config = write_config(tmp_path / "project", dataset)

    with pytest.raises(DatasetError, match=TARGET):
        seal(config, home)


def test_dataset_too_small_for_three_parts_is_rejected(tmp_path, home):
    dataset = write_dataset(tmp_path / "raw" / "data.csv", rows=2)
    config = write_config(tmp_path / "project", dataset)

    with pytest.raises(DatasetError, match="rows"):
        seal(config, home)


def test_missing_dataset_file_is_rejected(tmp_path, home):
    config = write_config(tmp_path / "project", tmp_path / "raw" / "absent.csv")

    with pytest.raises(DatasetError, match="not found"):
        seal(config, home)


def test_open_before_seal_is_rejected(tmp_path, home):
    with pytest.raises(NotSealedError):
        open_once(tmp_path, home, "c1")


def test_turkish_and_space_paths_seal_and_open(tmp_path):
    dataset = write_dataset(tmp_path / "veri ğüş" / "müşteri.csv")
    config = write_config(tmp_path / "Masaüstü" / "çalışma alanı", dataset)
    home = tmp_path / "ev dizini ı"

    seal(config, home)

    assert len(open_once(config.workspace, home, "c1").frame) == 20


def test_seal_interrupted_at_the_ledger_can_be_retried(config, home, monkeypatch):
    def broken_append(self, event, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text('{"half": "written"}\n', encoding="utf-8")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(Ledger, "append", broken_append)
        with pytest.raises(OSError):
            seal(config, home)

    manifest = seal(config, home)

    assert read_manifest(config.workspace) == manifest
    assert project_ledger(config.workspace, home).verify_chain() is True


def test_seal_fixes_the_metric_in_the_trusted_manifest(config, home):
    assert seal(config, home).metric == "accuracy"


@pytest.mark.parametrize("metric", ["roc_auc", "rmse", "mae"])
def test_numeric_metric_on_text_labels_is_refused_at_seal(tmp_path, home, metric):
    dataset = tmp_path / "raw" / "data.csv"
    dataset.parent.mkdir()
    pd.DataFrame({"x1": range(50), TARGET: ["yes", "no"] * 25}).to_csv(dataset, index=False)
    config = write_config(tmp_path / "project", dataset)
    config = dataclasses.replace(config, metric=metric)

    with pytest.raises(DatasetError, match=f"{metric} needs a numeric target"):
        seal(config, home)


def test_roc_auc_needs_a_two_class_target(tmp_path, home):
    dataset = tmp_path / "raw" / "data.csv"
    dataset.parent.mkdir()
    pd.DataFrame({"x1": range(60), TARGET: [0, 1, 2] * 20}).to_csv(dataset, index=False)
    config = dataclasses.replace(write_config(tmp_path / "project", dataset), metric="roc_auc")

    with pytest.raises(DatasetError, match="two classes"):
        seal(config, home)


def test_seal_records_whether_the_model_may_be_pretrained(config, home):
    assert seal(dataclasses.replace(config, pretrained=True), home).pretrained is True


def test_known_after_columns_reach_no_part_of_the_split(tmp_path, home):
    dataset = add_outcome_after(write_dataset(tmp_path / "raw" / "data.csv"))
    config = dataclasses.replace(
        write_config(tmp_path / "project", dataset), known_after=(OUTCOME_AFTER,)
    )

    manifest = seal(config, home)

    assert manifest.known_after == [OUTCOME_AFTER]
    assert list(workspace_csv(config, "train.csv").columns) == ["id", "x1", TARGET]
    assert list(workspace_csv(config, "dev_features.csv").columns) == ["id", "x1"]
    assert list(open_once(config.workspace, home, "c1").frame.columns) == ["id", "x1", TARGET]


def test_known_after_column_missing_from_the_dataset_seals_nothing(config, home):
    with pytest.raises(ConfigError, match=r"data\.known_after .*'absent'"):
        seal(dataclasses.replace(config, known_after=("absent",)), home)

    assert not (config.workspace / ".skeptic").exists()
    assert not home.exists()
