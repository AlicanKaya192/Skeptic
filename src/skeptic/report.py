"""Turning a verdict into a report people can read and share."""

from string import Template

from skeptic.detectors.base import Finding
from skeptic.verdict import Verdict

FORMATS = ("markdown",)

_MARKDOWN = Template("""\
# Skeptic report

**Verdict: $label**

$reason.

| | $metric |
|---|---|
| Claimed gain (best of $dev_evals dev evals, against the baseline) | $claimed |
| Verified gain on the holdout | $verified |
| Baseline | $baseline |
| Findings | $blocking blocking, $warnings warnings, $infos notes |
| Runner | $runner ($isolation) |

$holdout

## Findings

$findings
""")


def render(verdict: Verdict, fmt: str = "markdown") -> str:
    if fmt not in FORMATS:
        raise ValueError(f"unknown report format {fmt!r}; available: {', '.join(FORMATS)}")
    counts = {
        severity: sum(1 for finding in verdict.findings if finding.severity == severity)
        for severity in ("blocking", "warning", "info")
    }
    return _MARKDOWN.substitute(
        label=verdict.label,
        reason=verdict.reason[0].upper() + verdict.reason[1:],
        metric=verdict.metric,
        dev_evals=verdict.dev_evals,
        claimed=(
            f"{verdict.claimed_gain:+.4f} (dev {verdict.best_dev_score:.4f} "
            f"against {verdict.baseline_dev_score:.4f})"
        ),
        verified=_verified_gain(verdict),
        baseline=_cell(verdict.baseline),
        blocking=counts["blocking"],
        warnings=counts["warning"],
        infos=counts["info"],
        runner=verdict.runner,
        isolation="isolated" if verdict.isolated else "not isolated: same user, same machine",
        holdout=_holdout_section(verdict),
        findings=_findings_table(verdict.findings),
    )


def _verified_gain(verdict: Verdict) -> str:
    interval = verdict.interval
    if not verdict.holdout_opened:
        return "not measured: the holdout was not opened"
    if interval is None:
        return "not measured: the candidate failed on the holdout"
    return (
        f"{interval.gain:+.4f} ({interval.level:.0%} interval {interval.low:+.4f} to "
        f"{interval.high:+.4f}, {interval.resamples} paired bootstrap resamples)"
    )


def _holdout_section(verdict: Verdict) -> str:
    if not verdict.holdout_opened:
        return (
            "The holdout was not opened, because a blocking finding came first. It stays "
            "sealed and can still verify a fixed candidate."
        )
    if verdict.interval is None:
        return (
            "The holdout was opened once, but the candidate failed on it, so no gain was "
            "measured. The holdout cannot verify another candidate."
        )
    lines = [
        f"On the holdout the candidate scored {verdict.holdout_score:.4f} and the baseline "
        f"{verdict.baseline_holdout_score:.4f}. The holdout has now been opened once and "
        "cannot verify another candidate."
    ]
    if verdict.seed_scores:
        scores = verdict.seed_scores
        lines.append(
            f"Under {len(scores)} seeds the agent never saw, the candidate scored "
            f"{min(scores):.4f} to {max(scores):.4f} on the holdout."
        )
    return " ".join(lines)


def _findings_table(findings: tuple[Finding, ...]) -> str:
    if not findings:
        return "None."
    rows = ["| Severity | Detector | Code | Evidence | Location |", "|---|---|---|---|---|"]
    order = {"blocking": 0, "warning": 1, "info": 2}
    for finding in sorted(findings, key=lambda finding: order[finding.severity]):
        cells = [
            finding.severity,
            finding.detector,
            finding.code,
            finding.evidence,
            finding.location or "",
        ]
        rows.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    return "\n".join(rows)


def _cell(text: str) -> str:
    """Text that stays inside one Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
