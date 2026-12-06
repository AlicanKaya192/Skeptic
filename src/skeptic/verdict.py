"""What ``skeptic verify`` concludes, and the rule it concludes it by (plan §16.3).

A claim is only ever verified or not verified; Skeptic never calls a claim refuted, since
failing to confirm a gain is not proof that there is none.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from skeptic.detectors.base import Finding
from skeptic.stats.bootstrap import GainInterval

VERIFIED = "verified"
NOT_VERIFIED = "not verified"
UNDERPOWERED = "underpowered"


@dataclass(frozen=True)
class Verdict:
    status: str
    reason: str
    isolated: bool
    runner: str
    metric: str
    baseline: str
    dev_evals: int
    best_dev_score: float
    baseline_dev_score: float
    # Gains are oriented so that positive is an improvement, also for error metrics.
    claimed_gain: float
    holdout_opened: bool
    # None while the holdout stays sealed, or when the candidate failed on it.
    interval: GainInterval | None
    holdout_score: float | None
    baseline_holdout_score: float | None
    # The candidate's holdout score under seeds it never saw.
    seed_scores: tuple[float, ...]
    findings: tuple[Finding, ...]

    @property
    def label(self) -> str:
        if self.status == VERIFIED and not self.isolated:
            return f"{VERIFIED} (not isolated)"
        return self.status

    @property
    def blocking(self) -> tuple[Finding, ...]:
        return tuple(finding for finding in self.findings if finding.severity == "blocking")


def judge(
    findings: Sequence[Finding],
    interval: GainInterval | None,
    seed_gains: Sequence[float] = (),
) -> tuple[str, str]:
    """(status, reason) in the plan's order: findings, the interval, its width, then seeds.

    ``seed_gains`` are the candidate's holdout gains over the baseline under seeds the
    agent never saw (positive is better); a gain one of them loses was luck (B-429).
    """
    blocking = sum(1 for finding in findings if finding.severity == "blocking")
    if blocking:
        plural = "" if blocking == 1 else "s"
        return NOT_VERIFIED, f"{blocking} blocking finding{plural}; the holdout gain does not count"
    if interval is None:
        return NOT_VERIFIED, "the candidate was not scored on the holdout"
    if interval.low <= 0:
        return NOT_VERIFIED, (
            f"the {interval.level:.0%} interval of the gain reaches zero or below "
            f"({interval.low:+.4f})"
        )
    if interval.underpowered:
        return UNDERPOWERED, (
            f"the {interval.level:.0%} interval ({interval.width:.4f} wide) is wider than "
            f"the gain it measures ({interval.gain:+.4f}); more holdout rows are needed"
        )
    lost = [gain for gain in seed_gains if gain <= 0]
    if lost:
        return UNDERPOWERED, (
            f"under {len(lost)} of {len(seed_gains)} unseen seeds the candidate did not beat "
            f"the baseline on the holdout (worst {min(lost):+.4f}); the gain depends on the seed"
        )
    return VERIFIED, f"the {interval.level:.0%} interval of the gain stays above zero"
