"""Metrics Skeptic computes in its own process, so a candidate cannot patch them."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Metric:
    name: str
    higher_is_better: bool
    needs_numbers: bool
    # (y_true, y_pred) -> score; inputs are already checked for length and missing values.
    compute: Callable[[np.ndarray, np.ndarray], float]
    # Undefined unless every class is present, so resampling must keep each class's count.
    needs_every_class: bool = False


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(_as_labels(y_true, y_pred) == _as_labels(y_pred, y_true)))


def _as_labels(values: np.ndarray, other: np.ndarray) -> np.ndarray:
    # 1 and 1.0 are the same class; "1" and 1 are not unless both sides are text.
    both_numeric = pd.api.types.is_numeric_dtype(values) and pd.api.types.is_numeric_dtype(other)
    return values.astype(float) if both_numeric else values.astype(str)


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney form: the share of positive-negative pairs ranked correctly, ties half."""
    classes = np.unique(y_true)
    if len(classes) != 2:
        raise ValueError(f"roc_auc needs exactly two classes in the labels, found {len(classes)}")
    positive = y_true == classes[1]
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    positives, negatives = int(positive.sum()), int((~positive).sum())
    rank_sum = ranks[positive].sum() - positives * (positives + 1) / 2
    return float(rank_sum / (positives * negatives))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


METRICS: dict[str, Metric] = {
    metric.name: metric
    for metric in (
        Metric("accuracy", higher_is_better=True, needs_numbers=False, compute=_accuracy),
        Metric(
            "roc_auc",
            higher_is_better=True,
            needs_numbers=True,
            compute=_roc_auc,
            needs_every_class=True,
        ),
        Metric("rmse", higher_is_better=False, needs_numbers=True, compute=_rmse),
        Metric("mae", higher_is_better=False, needs_numbers=True, compute=_mae),
    )
}
