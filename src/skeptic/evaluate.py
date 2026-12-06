"""Reading a candidate's predictions and scoring them against labels it never saw."""

from pathlib import Path

import numpy as np
import pandas as pd

from skeptic.errors import SkepticError
from skeptic.metrics import METRICS

PREDICTION_COLUMN = "prediction"


class PredictionsError(SkepticError):
    pass


def read_predictions(path: Path, rows: int) -> np.ndarray:
    """One prediction per evaluation row, in the order the rows were given."""
    if not path.is_file():
        raise PredictionsError(f"predictions file {path} was not written by the run")
    try:
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise PredictionsError(f"cannot read predictions {path}: {error}") from None
    column = _prediction_column(frame, path)
    if len(column) != rows:
        raise PredictionsError(f"predictions {path} has {len(column)} rows, expected {rows}")
    if column.isna().any():
        raise PredictionsError(f"predictions {path} has missing values")
    return column.to_numpy()


def _prediction_column(frame: pd.DataFrame, path: Path) -> pd.Series:
    if len(frame.columns) == 1:
        return frame.iloc[:, 0]
    if PREDICTION_COLUMN in frame.columns:
        return frame[PREDICTION_COLUMN]
    raise PredictionsError(
        f"predictions {path} has several columns; keep one or add a column named "
        f"'{PREDICTION_COLUMN}'"
    )


def evaluate(predictions: np.ndarray, y_true: np.ndarray, metric: str) -> float:
    spec = METRICS[metric]
    if spec.needs_numbers:
        predictions = _predictions_as_numbers(predictions, metric)
        y_true = _labels_as_numbers(y_true, metric)
    try:
        return spec.compute(y_true, predictions)
    except ValueError as error:
        raise PredictionsError(str(error)) from None


def _predictions_as_numbers(values: np.ndarray, metric: str) -> np.ndarray:
    try:
        return np.asarray(values, dtype=float)
    except ValueError:
        raise PredictionsError(
            f"{metric} needs numeric predictions, got values such as {str(values[0])!r}"
        ) from None


def _labels_as_numbers(values: np.ndarray, metric: str) -> np.ndarray:
    # Seal refuses such projects; the message must never echo a hidden label.
    try:
        return np.asarray(values, dtype=float)
    except ValueError:
        raise PredictionsError(
            f"{metric} needs a numeric target, but the labels are text"
        ) from None
