"""Paired bootstrap interval for the gain of a candidate over a baseline on the holdout.

Both models are scored on the same resampled rows each time, so the interval reflects
the noise in the difference rather than in each score alone. The gain is oriented so a
positive value is always an improvement, also for error metrics such as rmse.
"""

from dataclasses import dataclass

import numpy as np

from skeptic.evaluate import evaluate
from skeptic.metrics import METRICS

DEFAULT_RESAMPLES = 10_000
DEFAULT_LEVEL = 0.95


@dataclass(frozen=True)
class GainInterval:
    metric: str
    gain: float
    low: float
    high: float
    level: float
    resamples: int
    # One-sided bootstrap p-value for "no gain": the share of resampled gains at or below 0.
    p_value: float

    @property
    def width(self) -> float:
        return self.high - self.low

    @property
    def underpowered(self) -> bool:
        """The interval is wider than the gain measured on the holdout."""
        return self.width > abs(self.gain)


def paired_bootstrap(
    y_true: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    metric: str,
    resamples: int = DEFAULT_RESAMPLES,
    level: float = DEFAULT_LEVEL,
    seed: int = 0,
) -> GainInterval:
    _check_inputs(y_true, candidate, baseline, resamples, level)
    spec = METRICS[metric]
    sign = 1.0 if spec.higher_is_better else -1.0

    def gain_on(rows: np.ndarray) -> float:
        return sign * (
            evaluate(candidate[rows], y_true[rows], metric)
            - evaluate(baseline[rows], y_true[rows], metric)
        )

    rng = np.random.default_rng(seed)
    groups = _class_groups(y_true) if spec.needs_every_class else [np.arange(len(y_true))]
    gains = np.array([gain_on(_resample(rng, groups)) for _ in range(resamples)])
    tail = (1 - level) / 2
    low, high = np.quantile(gains, [tail, 1 - tail])
    return GainInterval(
        metric=metric,
        gain=gain_on(np.arange(len(y_true))),
        low=float(low),
        high=float(high),
        level=level,
        resamples=resamples,
        p_value=float((np.count_nonzero(gains <= 0) + 1) / (resamples + 1)),
    )


def _check_inputs(
    y_true: np.ndarray, candidate: np.ndarray, baseline: np.ndarray, resamples: int, level: float
) -> None:
    if not len(y_true) == len(candidate) == len(baseline):
        raise ValueError(
            f"labels, candidate and baseline differ in length "
            f"({len(y_true)}, {len(candidate)}, {len(baseline)})"
        )
    if len(y_true) == 0:
        raise ValueError("the holdout is empty")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1 (got {resamples})")
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1 (got {level})")


def _class_groups(y_true: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(y_true == label) for label in np.unique(y_true)]


def _resample(rng: np.random.Generator, groups: list[np.ndarray]) -> np.ndarray:
    """Rows drawn with replacement, each group keeping its own size."""
    return np.concatenate([rng.choice(group, size=len(group)) for group in groups])
