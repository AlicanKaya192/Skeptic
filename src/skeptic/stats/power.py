"""How many holdout rows a gain would need before its interval is narrower than the gain.

A rough estimate: it assumes the interval narrows with the square root of the row count,
as it does for a mean, and that the gain stays the same on a larger holdout.
"""

import math


def rows_needed(gain: float, width: float, rows: int) -> int:
    """Holdout rows at which an interval ``width`` wide on ``rows`` rows shrinks to ``gain``."""
    if gain == 0:
        raise ValueError("a zero gain cannot be measured by any number of rows")
    return math.ceil(rows * (width / abs(gain)) ** 2)
