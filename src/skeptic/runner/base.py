"""What every runner shares: the command protocol, limits and the run result.

The user's own training command runs unchanged apart from where it finds its data. Skeptic
passes the paths and the seed both as placeholders in ``run.command`` and as environment
variables, so a script can take them as arguments or read them from the environment:

    {train}        SKEPTIC_TRAIN        training rows, with the target column
    {eval}         SKEPTIC_EVAL         rows to predict, without the target column
    {predictions}  SKEPTIC_PREDICTIONS  where the script writes one prediction per row
    {seed}         SKEPTIC_SEED         random seed for this run
"""

import os
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from skeptic.errors import SkepticError

DEFAULT_OUTPUT_BYTES = 1_000_000
PLACEHOLDERS = {
    "train": "SKEPTIC_TRAIN",
    "eval": "SKEPTIC_EVAL",
    "predictions": "SKEPTIC_PREDICTIONS",
    "seed": "SKEPTIC_SEED",
}

RunStatus = Literal["ok", "failed", "timeout"]


class RunnerError(SkepticError):
    pass


@dataclass(frozen=True)
class CommandSpec:
    command: str
    workdir: Path
    predictions: Path


@dataclass(frozen=True)
class SplitView:
    train: Path
    features: Path


@dataclass(frozen=True)
class Limits:
    timeout_s: float
    output_bytes: int = DEFAULT_OUTPUT_BYTES


@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    exit_code: int | None
    duration_s: float
    stdout: str
    stderr: str
    output_truncated: bool


class Runner(Protocol):
    name: str
    isolated: bool

    def run(self, spec: CommandSpec, data: SplitView, seed: int, limits: Limits) -> RunResult: ...


def run_values(train: str, features: str, predictions: str, seed: int) -> dict[str, str]:
    """Placeholder name -> value, as the candidate will see the paths."""
    return {"train": train, "eval": features, "predictions": predictions, "seed": str(seed)}


def environment_for(values: Mapping[str, str]) -> dict[str, str]:
    return {PLACEHOLDERS[name]: value for name, value in values.items()}


def build_argv(command: str, values: Mapping[str, str]) -> list[str]:
    """Split ``command`` first, then fill placeholders, so a path never needs quoting."""
    argv = parse_command(command)
    for name, value in values.items():
        argv = [argument.replace(f"{{{name}}}", value) for argument in argv]
    return argv


def parse_command(command: str) -> list[str]:
    if not command.strip():
        raise RunnerError("run.command is empty")
    argv = _split_windows(command) if os.name == "nt" else shlex.split(command)
    if not argv:
        raise RunnerError("run.command is empty")
    return argv


def _split_windows(command: str) -> list[str]:
    # Windows programs receive one string; this is the parser they apply to it, so
    # backslashes in paths survive the way users expect.
    import ctypes
    from ctypes import wintypes

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    shell32.CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    shell32.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    count = ctypes.c_int()
    argv = shell32.CommandLineToArgvW(command, ctypes.byref(count))
    if not argv:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return [argv[index] for index in range(count.value)]
    finally:
        kernel32.LocalFree(argv)
