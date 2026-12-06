"""A dev score found by trying seeds rather than by improving the model (plan §16.3).

The best scored dev eval in the ledger is compared with the same candidate run under
seeds it never saw. A claim above that spread, after several seeds were tried, is a
warning; it is not blocking on its own, since many dev looks also inflate a score.
"""

from collections.abc import Callable

from skeptic.detectors.base import AuditContext, Finding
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
        scored = [
            entry["data"]
            for entry in context.ledger
            if entry.get("event") == "eval" and entry["data"].get("status") == "ok"
        ]
        seeds = {data["seed"] for data in scored}
        if len(seeds) < 2:
            return []
        sign = 1.0 if METRICS[context.metric].higher_is_better else -1.0
        best = max(scored, key=lambda data: sign * data["score"])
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
        if sign * best["score"] > upper:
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
