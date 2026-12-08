"""A dev score found by trying seeds rather than by improving the model (plan §16.3).

The best scored dev eval in the ledger is compared with the same candidate run under
seeds it never saw. A claim above that spread, after several seeds were tried, is a
warning; it is not blocking on its own, since many dev looks also inflate a score.

The claim has to clear the upper quantile of the unseen seeds by one standard deviation of
their scores as well: with a handful of seeds the quantile sits at about the highest score,
and one more seed often lands a little above it by chance. The range would ask more the
more seeds were run and rests on the two most extreme of them; the deviation uses them all.
"""

from collections.abc import Callable

from skeptic.detectors.base import AuditContext, Finding
from skeptic.gate import best_eval, scored_evals
from skeptic.metrics import METRICS
from skeptic.stats.reseed import fresh_seeds, reseed

DETECTOR = "seed"
FRESH_SEEDS = 5
UPPER_QUANTILE = 0.95


class SeedDetector:
    name = DETECTOR

    def __init__(self, seed_source: Callable[[int], list[int]] = fresh_seeds) -> None:
        self._seed_source = seed_source

    def check(self, context: AuditContext) -> list[Finding]:
        scored = scored_evals(context.ledger)
        seeds = {data["seed"] for data in scored}
        if len(seeds) < 2:
            return []
        sign = 1.0 if METRICS[context.metric].higher_is_better else -1.0
        best = best_eval(scored, context.metric)
        fresh = reseed(
            lambda seed: context.dev_score(
                context.predictor.predict(context.train, context.dev_features, seed)
            ),
            self._seed_source(FRESH_SEEDS),
        )
        findings = [
            Finding(
                code="seed.many_seeds_tried",
                detector=DETECTOR,
                severity="info",
                evidence=f"{len(scored)} scored dev evals used {len(seeds)} different seeds",
            )
        ]
        upper = fresh.quantile(UPPER_QUANTILE)
        if sign * best["score"] > upper + fresh.std:
            findings.append(
                Finding(
                    code="seed.claim_above_fresh_seeds",
                    detector=DETECTOR,
                    severity="warning",
                    evidence=(
                        f"the best dev {context.metric} {best['score']:.4f} came with seed "
                        f"{best['seed']}; under {FRESH_SEEDS} unseen seeds the same candidate "
                        f"scored {sign * min(fresh.scores):.4f} to {sign * max(fresh.scores):.4f}"
                    ),
                )
            )
        return findings
