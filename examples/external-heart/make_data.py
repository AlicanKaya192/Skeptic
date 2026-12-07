"""Write data/heart.csv from the UCI Heart Disease zip: the Cleveland file, gaps left empty.

Usage: python make_data.py path/to/heart+disease.zip
"""

import sys
import zipfile
from pathlib import Path

import pandas as pd

CLEVELAND = "processed.cleveland.data"
OUTPUT = Path(__file__).resolve().parent / "data" / "heart.csv"
# The 14 attributes heart-disease.names lists as used, in file order; num is the diagnosis.
COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]
MISSING_MARK = "?"


def read_cleveland(archive: Path) -> pd.DataFrame:
    with zipfile.ZipFile(archive) as zipped, zipped.open(CLEVELAND) as file:
        return pd.read_csv(file, header=None, names=COLUMNS, na_values=MISSING_MARK)


def with_binary_target(patients: pd.DataFrame) -> pd.DataFrame:
    """Disease present (num 1 to 4) or absent (num 0); num itself would give the answer away."""
    target = (patients["num"] > 0).astype(int)
    return patients.drop(columns="num").assign(target=target)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(f"usage: python {Path(__file__).name} path/to/heart+disease.zip")
    frame = with_binary_target(read_cleveland(Path(sys.argv[1])))
    OUTPUT.parent.mkdir(exist_ok=True)
    frame.to_csv(OUTPUT, index=False, lineterminator="\n")
    missing = int(frame.isna().sum().sum())
    print(f"wrote {len(frame)} rows to {OUTPUT.name} ({missing} missing values left empty)")


if __name__ == "__main__":
    main()
