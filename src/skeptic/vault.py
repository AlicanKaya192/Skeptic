"""Splitting a dataset and keeping its dev labels and holdout away from the agent.

The workspace (readable by the agent) gets ``.skeptic/data/train.csv`` and the dev rows
without their target, plus a copy of ``manifest.json`` and the ledger. Dev labels, the
holdout, the keys, the trusted manifest, the "holdout opened" marker and registries of
sealed workspaces and sealed datasets live in the Skeptic home, outside the workspace, so
deleting or editing workspace files cannot unlock a second split or a second look at the
holdout, and a copy of the data sealed in another workspace shows. Dev labels and holdout
are encrypted with AES-GCM, which also detects any change to the stored files.
"""

import hashlib
import io
import json
import os
import re
import secrets
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from skeptic import __version__
from skeptic._files import atomic_write_bytes
from skeptic.config import Config, ConfigError, SplitSpec, gap_span
from skeptic.errors import SkepticError
from skeptic.ledger import Ledger
from skeptic.metrics import METRICS
from skeptic.runner.base import RunnerError, parse_command

SKEPTIC_DIR = ".skeptic"
DATA_DIR = "data"
TRAIN_FILE = "train.csv"
DEV_FEATURES_FILE = "dev_features.csv"
MANIFEST_FILE = "manifest.json"
PARQUET_SUFFIX = ".parquet"
PARQUET_EXTRA = "skeptic-ml[parquet]"
LEDGER_FILE = "ledger.jsonl"

PROJECTS_DIR = "projects"
WORKSPACES_DIR = "workspaces"
DATASETS_DIR = "datasets"
KEYS_FILE = "keys.json"
DEV_LABELS_FILE = "dev_labels.enc"
HOLDOUT_FILE = "holdout.enc"
OPENED_MARKER = "holdout.opened"
LEDGER_HEAD_FILE = "ledger_head.json"

KEY_BITS = 256
LEDGER_KEY_BYTES = 32
NONCE_BYTES = 12
SEED_LIMIT = 2**32
PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600
PROJECT_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


class VaultError(SkepticError):
    pass


class DatasetError(VaultError):
    pass


class UnsafeLocationError(VaultError):
    pass


class AlreadySealedError(VaultError):
    pass


class NotSealedError(VaultError):
    pass


class VaultIntegrityError(VaultError):
    pass


class HoldoutAlreadyOpened(VaultError):
    pass


@dataclass(frozen=True)
class VaultManifest:
    project_id: str
    skeptic_version: str
    created_at: str
    target: str
    metric: str
    seed: int
    rows: dict[str, int]
    sha256: dict[str, str]
    pretrained: bool = False
    baseline: str | None = None
    # Workspace files the baseline command names, so editing them later shows.
    baseline_sha256: dict[str, str] = field(default_factory=dict)
    # Columns dropped from train, dev and holdout; manifests sealed before this field have none.
    known_after: list[str] = field(default_factory=list)
    # split.gap; manifests sealed before this field were split without a gap.
    gap: str | None = None
    # dataset_fingerprint of the data as read; None in manifests sealed before Skeptic 0.3.1.
    dataset_fingerprint: str | None = None


@dataclass(frozen=True)
class HoldoutData:
    frame: pd.DataFrame
    target: str


@dataclass(frozen=True)
class DevSplit:
    manifest: VaultManifest
    train: Path
    features: Path
    labels: np.ndarray


@dataclass(frozen=True)
class _Keys:
    vault: bytes
    ledger: bytes


@dataclass(frozen=True)
class _Split:
    train: pd.DataFrame
    dev: pd.DataFrame
    holdout: pd.DataFrame


@dataclass(frozen=True)
class SplitPlan:
    """A split made in memory: what ``seal`` writes, before anything is written."""

    # The dataset as it is split, columns in data.known_after already dropped.
    frame: pd.DataFrame
    seed: int
    parts: _Split
    # Of the dataset as read, so dropping other columns does not hide a copy.
    fingerprint: str

    @property
    def rows(self) -> dict[str, int]:
        return {
            "train": len(self.parts.train),
            "dev": len(self.parts.dev),
            "holdout": len(self.parts.holdout),
        }


def plan_split(config: Config, home: Path) -> SplitPlan:
    """Check the locations and the dataset and split it in memory; nothing is written."""
    _check_locations(config, home)
    raw = _read_dataset(config.dataset, config.target)
    frame = _drop_known_after(raw, config)
    _check_metric_fits_target(frame[config.target], config.metric)
    seed = config.split.seed if config.split.seed is not None else secrets.randbelow(SEED_LIMIT)
    split = _split(frame, config.split, seed)
    if config.metric == "roc_auc":
        _check_both_classes_in_scored_parts(split, config.target)
    return SplitPlan(frame=frame, seed=seed, parts=split, fingerprint=dataset_fingerprint(raw))


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """sha256 of the rows and column names, in any row or column order.

    A copy re-saved with its rows shuffled or its columns moved gets the same fingerprint;
    a copy with a row or a value changed does not.
    """
    columns = sorted(frame.columns, key=str)
    rows = np.sort(pd.util.hash_pandas_object(frame[columns], index=False).to_numpy())
    digest = hashlib.sha256(json.dumps([str(name) for name in columns]).encode("utf-8"))
    digest.update(rows.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SealOfSameData:
    project_id: str
    workspace: str
    sealed_at: str
    holdout_opened: bool


def seals_of_same_data(
    home: Path, fingerprint: str, exclude: str | None = None
) -> list[SealOfSameData]:
    """Projects in this home sealed from data with ``fingerprint``, oldest first."""
    folder = home / DATASETS_DIR / fingerprint
    if not folder.is_dir():
        return []
    seals = []
    for path in folder.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            project_id = record["project_id"]
            secret_dir = _secret_dir(home, project_id)
        except (ValueError, KeyError, TypeError) as error:
            raise VaultIntegrityError(f"{path} is damaged: {error}") from None
        if project_id == exclude:
            continue
        seals.append(
            SealOfSameData(
                project_id=project_id,
                workspace=record.get("workspace", ""),
                sealed_at=record.get("sealed_at", ""),
                holdout_opened=(secret_dir / OPENED_MARKER).exists(),
            )
        )
    return sorted(seals, key=lambda seal: seal.sealed_at)


def _record_dataset(home: Path, manifest: VaultManifest, workspace: Path) -> None:
    folder = home / DATASETS_DIR / str(manifest.dataset_fingerprint)
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "project_id": manifest.project_id,
        "workspace": str(workspace.resolve()),
        "sealed_at": manifest.created_at,
    }
    atomic_write_bytes(
        folder / f"{manifest.project_id}.json", json.dumps(record, ensure_ascii=False).encode()
    )


def seal(config: Config, home: Path, plan: SplitPlan | None = None) -> VaultManifest:
    """Split the dataset once and lock dev labels and holdout outside the workspace.

    ``plan`` is the split ``plan_split`` made for this config, so the dataset is read once;
    without it the split is made here.
    """
    if plan is None:
        plan = plan_split(config, home)
    else:
        # The workspace may have been sealed since the plan was made.
        _check_locations(config, home)

    project_id = uuid.uuid4().hex
    claim = _claim_workspace(home, config.workspace, project_id)
    try:
        return _write_vault(config, home, project_id, plan)
    except BaseException:
        # Release the claim so the user can retry; the half-written files are replaced then.
        claim.unlink(missing_ok=True)
        raise


def _write_vault(config: Config, home: Path, project_id: str, plan: SplitPlan) -> VaultManifest:
    split, seed = plan.parts, plan.seed
    secret_dir = _create_secret_dir(home, project_id)
    keys = _create_keys(secret_dir)
    data_dir = config.workspace / SKEPTIC_DIR / DATA_DIR
    dev_labels = _encrypt(keys.vault, project_id, DEV_LABELS_FILE, _csv(split.dev[[config.target]]))
    holdout = _encrypt(keys.vault, project_id, HOLDOUT_FILE, _csv(split.holdout))
    digests = {
        TRAIN_FILE: _write_and_hash(data_dir / TRAIN_FILE, _csv(split.train)),
        DEV_FEATURES_FILE: _write_and_hash(
            data_dir / DEV_FEATURES_FILE, _csv(split.dev.drop(columns=[config.target]))
        ),
        DEV_LABELS_FILE: _write_and_hash(secret_dir / DEV_LABELS_FILE, dev_labels),
        HOLDOUT_FILE: _write_and_hash(secret_dir / HOLDOUT_FILE, holdout),
    }

    manifest = VaultManifest(
        project_id=project_id,
        skeptic_version=__version__,
        created_at=datetime.now(UTC).isoformat(),
        target=config.target,
        metric=config.metric,
        seed=seed,
        rows=plan.rows,
        sha256=digests,
        pretrained=config.pretrained,
        baseline=config.baseline,
        baseline_sha256=command_files(config.baseline, config.workspace),
        known_after=list(config.known_after),
        gap=config.split.gap,
        dataset_fingerprint=plan.fingerprint,
    )
    manifest_text = (json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n").encode()
    # The copy in the home is the trusted one; the workspace copy is for reading only.
    atomic_write_bytes(secret_dir / MANIFEST_FILE, manifest_text)
    ledger = _ledger(config.workspace, secret_dir, keys)
    _set_aside_unsealed_ledger(ledger.path)
    ledger.append(
        "vault_sealed",
        {
            "project_id": project_id,
            "seed": seed,
            "rows": manifest.rows,
            "sha256": digests,
            "time_column": config.split.time_column,
            "group_column": config.split.group_column,
            "gap": config.split.gap,
        },
    )
    _record_dataset(home, manifest, config.workspace)
    # Written last: a workspace manifest means the seal finished.
    atomic_write_bytes(_manifest_path(config.workspace), manifest_text)
    return manifest


def _set_aside_unsealed_ledger(path: Path) -> None:
    """Keep, under another name, a ledger left by a seal that never finished."""
    if path.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path.rename(path.with_name(f"ledger.unsealed-{stamp}.jsonl"))


def open_once(workspace: Path, home: Path, candidate_id: str) -> HoldoutData:
    """Decrypt the holdout for ``candidate_id``; every later call raises HoldoutAlreadyOpened."""
    manifest, secret_dir = _sealed_project(workspace, home)
    keys = _load_keys(secret_dir)
    marker = secret_dir / OPENED_MARKER
    if marker.exists():
        raise HoldoutAlreadyOpened(_already_opened_message(manifest.project_id))

    plaintext = _decrypt(keys.vault, manifest.project_id, secret_dir / HOLDOUT_FILE)
    # Ledger first: if recording fails, the holdout is neither marked nor returned.
    _ledger(workspace, secret_dir, keys).append("holdout_opened", {"candidate_id": candidate_id})
    _mark_opened(marker, manifest.project_id, candidate_id)
    return HoldoutData(frame=pd.read_csv(io.BytesIO(plaintext)), target=manifest.target)


def holdout_opened(workspace: Path, home: Path) -> bool:
    """Whether the holdout was already opened, checked before any costly run."""
    _, secret_dir = _sealed_project(workspace, home)
    return (secret_dir / OPENED_MARKER).exists()


def already_opened_error(workspace: Path, home: Path) -> HoldoutAlreadyOpened:
    manifest, _ = _sealed_project(workspace, home)
    return HoldoutAlreadyOpened(_already_opened_message(manifest.project_id))


def command_files(command: str | None, workspace: Path) -> dict[str, str]:
    """sha256 of each workspace file a command names (such as ``baseline.py``)."""
    if command is None:
        return {}
    try:
        parts = parse_command(command)
    except RunnerError:
        return {}
    digests = {}
    for part in parts:
        path = (workspace / part).resolve()
        if path.is_file() and _is_inside(path, workspace):
            relative = path.relative_to(workspace.resolve()).as_posix()
            digests[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def open_dev(workspace: Path, home: Path) -> DevSplit:
    """The agent's split files, checked against the seal, and the hidden dev labels."""
    manifest, secret_dir = _sealed_project(workspace, home)
    data_dir = workspace / SKEPTIC_DIR / DATA_DIR
    for name in (TRAIN_FILE, DEV_FEATURES_FILE):
        _check_sealed_digest(data_dir / name, manifest.sha256[name])
    keys = _load_keys(secret_dir)
    labels = _decrypt(keys.vault, manifest.project_id, secret_dir / DEV_LABELS_FILE)
    return DevSplit(
        manifest=manifest,
        train=data_dir / TRAIN_FILE,
        features=data_dir / DEV_FEATURES_FILE,
        labels=pd.read_csv(io.BytesIO(labels))[manifest.target].to_numpy(),
    )


def _check_sealed_digest(path: Path, expected: str) -> None:
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        raise VaultIntegrityError(f"{path} is missing; it was written at seal time") from None
    if actual != expected:
        raise VaultIntegrityError(
            f"{path} differs from the sealed copy; restore it so scores stay comparable"
        )


def read_manifest(workspace: Path) -> VaultManifest:
    """The workspace copy of the manifest; informational, the agent can edit it."""
    path = _manifest_path(workspace)
    if not path.exists():
        raise NotSealedError(f"{workspace} is not sealed yet; run: skeptic init")
    return _load_manifest(path)


def project_ledger(workspace: Path, home: Path) -> Ledger:
    _, secret_dir = _sealed_project(workspace, home)
    return _ledger(workspace, secret_dir, _load_keys(secret_dir))


def _sealed_project(workspace: Path, home: Path) -> tuple[VaultManifest, Path]:
    """Find the project through the home registry and check the workspace manifest against it."""
    registry = _registry_path(home, workspace)
    if not registry.exists():
        raise NotSealedError(f"{workspace} is not sealed yet; run: skeptic init")
    try:
        project_id = json.loads(registry.read_text(encoding="utf-8"))["project_id"]
    except (ValueError, KeyError, TypeError) as error:
        raise VaultIntegrityError(f"{registry} is damaged: {error}") from None
    secret_dir = _secret_dir(home, project_id)
    trusted = _load_manifest(secret_dir / MANIFEST_FILE)
    if _load_manifest(_manifest_path(workspace)) != trusted:
        raise VaultIntegrityError(
            f"{_manifest_path(workspace)} differs from the sealed record; it was modified"
        )
    return trusted, secret_dir


def _load_manifest(path: Path) -> VaultManifest:
    try:
        return VaultManifest(**json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise VaultIntegrityError(f"manifest {path} is missing") from None
    except (ValueError, TypeError) as error:
        raise VaultIntegrityError(f"{path} is damaged: {error}") from None


def _registry_path(home: Path, workspace: Path) -> Path:
    normalized = os.path.normcase(str(workspace.resolve()))
    key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return home / WORKSPACES_DIR / f"{key}.json"


def _claim_workspace(home: Path, workspace: Path, project_id: str) -> Path:
    registry = _registry_path(home, workspace)
    registry.parent.mkdir(parents=True, exist_ok=True)
    record = {"workspace": str(workspace.resolve()), "project_id": project_id}
    try:
        with registry.open("x", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False)
    except FileExistsError:
        raise AlreadySealedError(_already_sealed_message(workspace)) from None
    return registry


def _already_sealed_message(workspace: Path) -> str:
    return f"{workspace} is already sealed; a new split would let anyone pick a friendlier one"


def _check_locations(config: Config, home: Path) -> None:
    workspace = config.workspace.resolve()
    if _manifest_path(workspace).exists() or _registry_path(home, workspace).exists():
        raise AlreadySealedError(_already_sealed_message(workspace))
    if _is_inside(config.dataset, workspace):
        raise UnsafeLocationError(
            f"dataset {config.dataset} is inside the workspace {workspace}; move it outside "
            "so the agent cannot read the holdout rows, then update data.path"
        )
    if _is_inside(home, workspace):
        raise UnsafeLocationError(
            f"Skeptic home {home} is inside the workspace {workspace}; "
            "set SKEPTIC_HOME to a folder outside it"
        )


def _is_inside(path: Path, folder: Path) -> bool:
    return path.resolve().is_relative_to(folder.resolve())


def _check_metric_fits_target(target: pd.Series, metric: str) -> None:
    if METRICS[metric].needs_numbers and not pd.api.types.is_numeric_dtype(target):
        raise DatasetError(
            f"{metric} needs a numeric target, but '{target.name}' holds text; "
            "encode it as numbers or use accuracy"
        )
    classes = target.nunique()
    if metric == "roc_auc" and classes != 2:
        raise DatasetError(f"roc_auc needs a target with two classes, found {classes}")


def _check_both_classes_in_scored_parts(split: _Split, target: str) -> None:
    for part, frame in (("dev", split.dev), ("holdout", split.holdout)):
        if frame[target].nunique() < 2:
            raise DatasetError(
                f"the {part} part holds one class only, so roc_auc cannot be computed; "
                "add rows or set another split.seed"
            )


def _read_dataset(path: Path, target: str) -> pd.DataFrame:
    if not path.is_file():
        raise DatasetError(f"dataset {path} not found")
    if path.suffix.lower() == PARQUET_SUFFIX:
        frame = _read_parquet(path)
    else:
        try:
            frame = pd.read_csv(path)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
            raise DatasetError(f"cannot read dataset {path}: {error}") from None
    if target not in frame.columns:
        raise DatasetError(f"target column '{target}' not found in {path}")
    return frame


def _read_parquet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except ImportError:
        # pyarrow comes with an optional extra, so a CSV-only install stays small.
        raise DatasetError(
            f"reading the Parquet dataset {path} needs pyarrow; "
            f'install it with: pip install "{PARQUET_EXTRA}"'
        ) from None
    except (ValueError, OSError, NotImplementedError) as error:
        # pyarrow reports a damaged file as ArrowInvalid, a ValueError, or as an OSError,
        # and a column type it cannot turn into pandas as ArrowNotImplementedError.
        raise DatasetError(f"cannot read dataset {path}: {error}") from None


def _drop_known_after(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    """The dataset without the columns recorded after the outcome, before any part is made.

    Dropped here, every file the split produces lacks them, and so does every later run.
    The split does not read them (config refuses split columns), so the rows stay the same.
    """
    for name in config.known_after:
        if name not in frame.columns:
            raise ConfigError(
                f"data.known_after names '{name}', which is not a column of {config.dataset}"
            )
    return frame.drop(columns=list(config.known_after))


def _split(frame: pd.DataFrame, spec: SplitSpec, seed: int) -> _Split:
    total = len(frame)
    dev_rows = round(total * spec.dev_fraction)
    holdout_rows = round(total * spec.holdout_fraction)
    if min(dev_rows, holdout_rows, total - dev_rows - holdout_rows) < 1:
        raise DatasetError(
            f"dataset has {total} rows, too few to give train, dev and holdout at least one each"
        )
    if spec.gap is not None:
        return _split_with_gap(frame, spec, dev_rows, holdout_rows)
    order, cuts = _row_order(frame, spec, seed)
    holdout_end = _first_cut_at_or_after(cuts, holdout_rows)
    dev_end = _first_cut_at_or_after(cuts, holdout_rows + dev_rows)
    if not 0 < holdout_end < dev_end < total:
        raise DatasetError(
            f"groups in '{spec.group_column}' are too large to give train, dev and holdout "
            "whole groups each; use smaller fractions or more groups"
        )
    return _Split(
        train=frame.iloc[order[dev_end:]],
        dev=frame.iloc[order[holdout_end:dev_end]],
        holdout=frame.iloc[order[:holdout_end]],
    )


def _row_order(frame: pd.DataFrame, spec: SplitSpec, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Row positions, holdout first, then dev, then train; and where parts may be cut."""
    rng = np.random.default_rng(seed)
    every_row = np.arange(len(frame) + 1)
    if spec.time_column:
        # Newest rows first: the holdout is the future, train the past.
        times = _times(frame, spec.time_column)
        return np.argsort(-times.astype("int64"), kind="stable"), every_row
    if spec.group_column:
        return _group_order(_column(frame, spec.group_column), rng)
    return rng.permutation(len(frame)), every_row


def _split_with_gap(
    frame: pd.DataFrame, spec: SplitSpec, dev_rows: int, holdout_rows: int
) -> _Split:
    """Newest rows to holdout, then dev, then train, at least ``split.gap`` apart.

    A row closer than the gap to the oldest row of the next part goes to no part, so no
    time stamp is shared by two parts. Dev and holdout keep their share of the rows;
    train gives up the rows the gaps take. Without a gap the split of 0.2.0 is kept.
    """
    times = _times(frame, spec.time_column)
    # A span in numpy's terms, so it is compared in the time column's own unit.
    gap = gap_span(spec.gap).to_timedelta64()
    order = np.argsort(-times.astype("int64"), kind="stable")
    holdout, rest = order[:holdout_rows], order[holdout_rows:]
    rest = rest[times[rest] <= times[holdout].min() - gap]
    dev, rest = rest[:dev_rows], rest[dev_rows:]
    _check_rows_left(dev, "dev", spec.gap)
    train = rest[times[rest] <= times[dev].min() - gap]
    _check_rows_left(train, "train", spec.gap)
    return _Split(train=frame.iloc[train], dev=frame.iloc[dev], holdout=frame.iloc[holdout])


def _check_rows_left(rows: np.ndarray, part: str, gap: str) -> None:
    if len(rows) == 0:
        raise DatasetError(
            f"split.gap of {gap} leaves no rows for the {part} part; use a shorter gap or "
            "data that spans more time"
        )


def _times(frame: pd.DataFrame, name: str) -> np.ndarray:
    """The time column as datetime64 without a zone; times with a zone are moved to UTC.

    pandas picks the unit (seconds, microseconds, ...), so these are datetime64, not numbers.
    A column without a zone is returned as pandas reads it, so its split stays the same.
    """
    column = _column(frame, name)
    try:
        times = pd.to_datetime(column, errors="raise")
    except (ValueError, TypeError) as error:
        if _all_have_offsets(column):
            # Different offsets, as across a summer time change: each value names one moment.
            return pd.to_datetime(column, utc=True).dt.tz_localize(None).to_numpy()
        # pandas follows its first line with advice on its own arguments; it is left out.
        reason = str(error).partition("\n")[0]
        raise DatasetError(
            f"time column '{name}' cannot be read as one kind of time: {reason}; write every "
            "value as a date or time, all with the same time zone or all without one"
        ) from None
    if isinstance(times.dtype, pd.DatetimeTZDtype):
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    missing = int(times.isna().sum())
    if missing:
        rows = "1 row has" if missing == 1 else f"{missing} rows have"
        raise DatasetError(
            f"time column '{name}': {rows} no time, so the rows cannot be put in order; "
            "fill in the times or drop those rows"
        )
    return times.to_numpy()


_OFFSET = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")


def _all_have_offsets(column: pd.Series) -> bool:
    """Whether every value is text that ends in a UTC offset, so none is ambiguous."""
    return all(isinstance(value, str) and _OFFSET.search(value.strip()) for value in column)


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        raise DatasetError(f"split column '{name}' not found in the dataset")
    return frame[name]


def _group_order(groups: pd.Series, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Whole groups in random order; parts may only be cut between groups."""
    members = [
        np.flatnonzero((groups == name).to_numpy()) for name in rng.permutation(groups.unique())
    ]
    cuts = np.concatenate([[0], np.cumsum([len(rows) for rows in members])])
    return np.concatenate(members), cuts


def _first_cut_at_or_after(cuts: np.ndarray, wanted: int) -> int:
    return int(cuts[np.searchsorted(cuts, wanted)])


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _write_and_hash(path: Path, data: bytes) -> str:
    atomic_write_bytes(path, data)
    return hashlib.sha256(data).hexdigest()


def _manifest_path(workspace: Path) -> Path:
    return workspace / SKEPTIC_DIR / MANIFEST_FILE


def _secret_dir(home: Path, project_id: str) -> Path:
    # The id comes from the workspace manifest, which the agent can edit.
    if not PROJECT_ID_PATTERN.fullmatch(project_id):
        raise VaultIntegrityError(f"project id {project_id!r} in the manifest is not valid")
    return home / PROJECTS_DIR / project_id


def _create_secret_dir(home: Path, project_id: str) -> Path:
    secret_dir = _secret_dir(home, project_id)
    secret_dir.mkdir(parents=True)
    _restrict(secret_dir, PRIVATE_DIR_MODE)
    return secret_dir


def _restrict(path: Path, mode: int) -> None:
    # Windows keeps per-user ACLs on the profile folder; chmod there only toggles read-only.
    if os.name == "posix":
        os.chmod(path, mode)


def _create_keys(secret_dir: Path) -> _Keys:
    keys = _Keys(vault=AESGCM.generate_key(KEY_BITS), ledger=secrets.token_bytes(LEDGER_KEY_BYTES))
    path = secret_dir / KEYS_FILE
    atomic_write_bytes(
        path, json.dumps({"vault": keys.vault.hex(), "ledger": keys.ledger.hex()}).encode()
    )
    _restrict(path, PRIVATE_FILE_MODE)
    return keys


def _load_keys(secret_dir: Path) -> _Keys:
    path = secret_dir / KEYS_FILE
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        return _Keys(vault=bytes.fromhex(stored["vault"]), ledger=bytes.fromhex(stored["ledger"]))
    except FileNotFoundError:
        raise VaultIntegrityError(f"vault keys not found at {path}") from None
    except (ValueError, KeyError, TypeError) as error:
        raise VaultIntegrityError(f"vault keys at {path} are damaged: {error}") from None


def _encrypt(key: bytes, project_id: str, name: str, plaintext: bytes) -> bytes:
    nonce = os.urandom(NONCE_BYTES)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, _associated_data(project_id, name))


def _decrypt(key: bytes, project_id: str, path: Path) -> bytes:
    try:
        blob = path.read_bytes()
    except FileNotFoundError:
        raise VaultIntegrityError(f"encrypted file {path} is missing") from None
    nonce, ciphertext = blob[:NONCE_BYTES], blob[NONCE_BYTES:]
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, _associated_data(project_id, path.name))
    except (InvalidTag, ValueError):
        # ValueError: the file is too short to even hold a nonce.
        raise VaultIntegrityError(f"{path} failed its integrity check; it was modified") from None


def _associated_data(project_id: str, name: str) -> bytes:
    return f"skeptic-vault:{project_id}:{name}".encode()


def _mark_opened(marker: Path, project_id: str, candidate_id: str) -> None:
    # Exclusive create: two concurrent openings cannot both succeed.
    try:
        with marker.open("x", encoding="utf-8") as file:
            json.dump(
                {"candidate_id": candidate_id, "opened_at": datetime.now(UTC).isoformat()}, file
            )
    except FileExistsError:
        raise HoldoutAlreadyOpened(_already_opened_message(project_id)) from None


def _already_opened_message(project_id: str) -> str:
    return (
        f"the holdout of project {project_id} was already opened once; "
        "a second look would turn it into another dev set"
    )


def _ledger(workspace: Path, secret_dir: Path, keys: _Keys) -> Ledger:
    return Ledger(
        path=workspace / SKEPTIC_DIR / LEDGER_FILE,
        key=keys.ledger,
        head_path=secret_dir / LEDGER_HEAD_FILE,
    )
