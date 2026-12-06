"""Running a model again with seeds the agent never saw, to see how much luck its score holds."""

import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

SEED_LIMIT = 2**32
MIN_SEEDS = 2


@dataclass(frozen=True)
class SeedStats:
    seeds: tuple[int, ...]
    scores: tuple[float, ...]

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores))

    @property
    def std(self) -> float:
        """Sample standard deviation across seeds."""
        return float(np.std(self.scores, ddof=1))

    def quantile(self, q: float) -> float:
        return float(np.quantile(self.scores, q))


def fresh_seeds(count: int) -> list[int]:
    """Distinct seeds from the OS random source, so an agent cannot have tuned for them."""
    seeds: set[int] = set()
    while len(seeds) < count:
        seeds.add(secrets.randbelow(SEED_LIMIT))
    return list(seeds)


def reseed(run: Callable[[int], float], seeds: Sequence[int]) -> SeedStats:
    """Score of ``run(seed)`` for every seed, in order."""
    if len(seeds) < MIN_SEEDS:
        raise ValueError(f"reseeding needs at least two seeds to show a spread (got {len(seeds)})")
    return SeedStats(seeds=tuple(seeds), scores=tuple(run(seed) for seed in seeds))
