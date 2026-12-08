"""Reading ``skeptic.toml`` and locating Skeptic's private storage."""

import math
import os
import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from skeptic.errors import SkepticError
from skeptic.metrics import METRICS

CONFIG_FILENAME = "skeptic.toml"
HOME_ENV = "SKEPTIC_HOME"
APP_DIR = "skeptic"
DEFAULT_DEV_FRACTION = 0.2
DEFAULT_HOLDOUT_FRACTION = 0.2
DEFAULT_TIMEOUT_S = 3600.0

_ALLOWED_KEYS = {
    "data": {"path", "target", "known_after"},
    "split": {"dev", "holdout", "seed", "time_column", "group_column", "gap"},
    "run": {"command", "predictions", "timeout", "image", "requirements"},
    "eval": {"metric", "pretrained"},
    "verify": {"baseline"},
}
# Keys above every table; TOML only puts a key there when it comes before the first table.
UPDATE_CHECK_KEY = "update_check"
_TOP_LEVEL_KEYS = {UPDATE_CHECK_KEY}
_MISSING = object()
# pandas reads a bare number as nanoseconds, so split.gap must name its unit.
_HAS_UNIT = re.compile(r"[A-Za-z]")


class ConfigError(SkepticError):
    pass


@dataclass(frozen=True)
class SplitSpec:
    dev_fraction: float = DEFAULT_DEV_FRACTION
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION
    seed: int | None = None
    # At most one: oldest rows train and newest holdout, or whole groups per part.
    time_column: str | None = None
    group_column: str | None = None
    # Time left out between time-ordered parts, as pandas reads it ("30D"); None = no gap.
    gap: str | None = None


@dataclass(frozen=True)
class RunSpec:
    command: str
    predictions: Path
    timeout_s: float = DEFAULT_TIMEOUT_S
    # Docker runner only: base image (None = Skeptic's default) and pip requirements file.
    image: str | None = None
    requirements: Path | None = None


@dataclass(frozen=True)
class Config:
    workspace: Path
    dataset: Path
    target: str
    split: SplitSpec
    run: RunSpec
    metric: str
    # The model may know the task before training (transfer learning); fixed at seal.
    pretrained: bool = False
    # Command the gain is measured against; None = a constant prediction. Fixed at seal.
    baseline: str | None = None
    # Columns recorded only after the outcome; dropped from every part at seal, fixed there.
    known_after: tuple[str, ...] = ()
    # False turns off the daily check for a newer Skeptic on PyPI.
    update_check: bool = True


def load_config(path: Path) -> Config:
    """Read and validate ``skeptic.toml``; relative paths resolve against its folder."""
    reader = _Reader(path, _read_toml(path))
    reader.reject_unknown_keys()
    workspace = path.resolve().parent
    split = SplitSpec(
        dev_fraction=reader.get("split", "dev", float, DEFAULT_DEV_FRACTION),
        holdout_fraction=reader.get("split", "holdout", float, DEFAULT_HOLDOUT_FRACTION),
        seed=reader.get("split", "seed", int, None),
        time_column=reader.get("split", "time_column", str, None),
        group_column=reader.get("split", "group_column", str, None),
        gap=reader.get("split", "gap", str, None),
    )
    _validate_split(path, split)
    target = reader.get("data", "target", str)
    known_after = reader.names("data", "known_after")
    _validate_known_after(path, known_after, target, split)
    timeout_s = reader.get("run", "timeout", float, DEFAULT_TIMEOUT_S)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ConfigError(f"{path}: run.timeout must be a positive number of seconds")
    metric = reader.get("eval", "metric", str)
    if metric not in METRICS:
        raise ConfigError(
            f"{path}: eval.metric must be one of {', '.join(METRICS)} (got {metric!r})"
        )
    return Config(
        workspace=workspace,
        dataset=(workspace / reader.get("data", "path", str)).resolve(),
        target=target,
        split=split,
        run=RunSpec(
            command=reader.get("run", "command", str),
            predictions=workspace / reader.get("run", "predictions", str),
            timeout_s=timeout_s,
            image=reader.get("run", "image", str, None),
            requirements=_optional_path(workspace, reader.get("run", "requirements", str, None)),
        ),
        metric=metric,
        pretrained=reader.get("eval", "pretrained", bool, False),
        baseline=reader.get("verify", "baseline", str, None),
        known_after=known_after,
        update_check=reader.top_level_flag(UPDATE_CHECK_KEY, True),
    )


def skeptic_home(environ: Mapping[str, str] | None = None) -> Path:
    """Folder outside every workspace that holds keys, encrypted splits and vault state."""
    env = os.environ if environ is None else environ
    if override := env.get(HOME_ENV):
        return Path(override)
    if sys.platform == "win32":
        local = env.get("LOCALAPPDATA")
        return (Path(local) if local else Path.home() / "AppData" / "Local") / APP_DIR
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR
    data_home = env.get("XDG_DATA_HOME")
    return (Path(data_home) if data_home else Path.home() / ".local" / "share") / APP_DIR


def _optional_path(workspace: Path, value: str | None) -> Path | None:
    return None if value is None else workspace / value


def _read_toml(path: Path) -> dict[str, object]:
    # Opening a folder fails with "Permission denied" on Windows, which hides the mistake.
    if path.is_dir():
        raise ConfigError(f"{path} is a folder; give the path to {CONFIG_FILENAME}")
    try:
        with path.open("rb") as file:
            return tomllib.load(file)
    except FileNotFoundError:
        raise ConfigError(f"{path}: config file not found") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: invalid TOML: {error}") from None


def gap_span(text: str) -> pd.Timedelta | None:
    """``split.gap`` as a span of time, or None when it is not a span above zero."""
    if not _HAS_UNIT.search(text):
        return None
    try:
        span = pd.Timedelta(text)
    except (ValueError, OverflowError):
        return None
    # NaT compares false with everything, so it is refused here too.
    return span if span > pd.Timedelta(0) else None


def _validate_split(path: Path, split: SplitSpec) -> None:
    if split.time_column and split.group_column:
        raise ConfigError(f"{path}: set split.time_column or group_column, not both")
    if split.gap is not None:
        if not split.time_column:
            raise ConfigError(
                f"{path}: split.gap needs split.time_column; it is the time left out "
                "between parts ordered by time"
            )
        if gap_span(split.gap) is None:
            raise ConfigError(
                f'{path}: split.gap must be a span of time above zero with a unit, such as "30D" '
                f"(got {split.gap!r})"
            )
    if split.seed is not None and split.seed < 0:
        raise ConfigError(f"{path}: split.seed must be 0 or greater (got {split.seed})")
    dev, holdout = split.dev_fraction, split.holdout_fraction
    finite = math.isfinite(dev) and math.isfinite(holdout)
    if not finite or dev <= 0 or holdout <= 0 or dev + holdout >= 1:
        raise ConfigError(
            f"{path}: split.dev and split.holdout must be above 0 and sum to less than 1 "
            f"so train keeps rows (got dev={dev}, holdout={holdout})"
        )


def _validate_known_after(
    path: Path, known_after: tuple[str, ...], target: str, split: SplitSpec
) -> None:
    # The split needs these columns and the score needs the target, so none can be dropped.
    needed = {
        split.time_column: "split.time_column",
        split.group_column: "split.group_column",
        target: "data.target",
    }
    for name in known_after:
        if name in needed:
            raise ConfigError(
                f"{path}: data.known_after cannot hold '{name}', the {needed[name]} column"
            )


@dataclass(frozen=True)
class _Reader:
    path: Path
    table: dict[str, object]

    def reject_unknown_keys(self) -> None:
        for section, values in self.table.items():
            if section in _TOP_LEVEL_KEYS:
                continue
            if section not in _ALLOWED_KEYS:
                raise ConfigError(f"{self.path}: unknown section [{section}]")
            if not isinstance(values, dict):
                raise ConfigError(f"{self.path}: [{section}] must be a table")
            for key in values:
                if key not in _ALLOWED_KEYS[section]:
                    raise ConfigError(f"{self.path}: unknown key {section}.{key}")

    def top_level_flag(self, key: str, default: bool) -> bool:
        value = self.table.get(key, default)
        if not isinstance(value, bool):
            raise ConfigError(f"{self.path}: {key} must be a bool")
        return value

    def get(self, section: str, key: str, kind: type, default: object = _MISSING):
        values = self.table.get(section, {})
        if key not in values:
            if default is _MISSING:
                raise ConfigError(f"{self.path}: {section}.{key} is required")
            return default
        value = values[key]
        accepted = (int, float) if kind is float else kind
        # bool is a subclass of int, so it is accepted only where a bool is asked for.
        if (kind is bool) != isinstance(value, bool) or not isinstance(value, accepted):
            raise ConfigError(f"{self.path}: {section}.{key} must be a {kind.__name__}")
        return kind(value)

    def names(self, section: str, key: str) -> tuple[str, ...]:
        values = self.table.get(section, {}).get(key, [])
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ConfigError(f"{self.path}: {section}.{key} must be a list of column names")
        return tuple(values)
