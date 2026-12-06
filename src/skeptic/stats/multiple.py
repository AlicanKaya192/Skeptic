"""Holm's step-down correction for comparing several finalists at once."""

from collections.abc import Sequence

DEFAULT_ALPHA = 0.05


def holm(p_values: Sequence[float], alpha: float = DEFAULT_ALPHA) -> list[bool]:
    """Which hypotheses are rejected, in the order the p-values were given.

    The k-th smallest p-value (k from 0) is compared with alpha / (m - k); the first one
    that fails stops the procedure, and every larger p-value is kept as well.
    """
    count = len(p_values)
    rejected = [False] * count
    for rank, index in enumerate(sorted(range(count), key=lambda i: p_values[i])):
        if p_values[index] > alpha / (count - rank):
            break
        rejected[index] = True
    return rejected
