"""Builders for the dataset and skeptic.toml that vault and CLI tests share."""

import json
from pathlib import Path

import pandas as pd

ROWS = 100
TARGET = "churned"


def write_dataset(path: Path, rows: int = ROWS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "id": [f"row-{index:04d}" for index in range(rows)],
            "x1": [index * 0.5 for index in range(rows)],
            TARGET: [index % 2 for index in range(rows)],
        }
    )
    frame.to_csv(path, index=False)
    return path


def write_config_file(
    workspace: Path,
    dataset: Path,
    seed: int | None = 7,
    command: str = "python train.py",
    run_extra: str = "",
) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    seed_line = f"seed = {seed}\n" if seed is not None else ""
    text = (
        f'[data]\npath = "{dataset.as_posix()}"\ntarget = "{TARGET}"\n'
        f"[split]\ndev = 0.2\nholdout = 0.2\n{seed_line}"
        # JSON string escapes are valid TOML basic-string escapes.
        f'[run]\ncommand = {json.dumps(command)}\npredictions = "predictions.csv"\n{run_extra}'
        '[eval]\nmetric = "accuracy"\n'
    )
    path = workspace / "skeptic.toml"
    path.write_text(text, encoding="utf-8")
    return path
