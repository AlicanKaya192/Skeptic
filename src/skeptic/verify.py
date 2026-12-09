"""``skeptic verify``: the one look at the holdout, and the verdict that comes with it.

Detectors that need no holdout run first. A blocking finding ends verification there and
the holdout stays sealed, so a fixed candidate can still be verified with it. Otherwise
the holdout is opened once: candidate and baseline are scored on it, the gain gets a
paired bootstrap interval, and the candidate runs again under seeds the agent never saw.
Every run's file access is checked; on a local runner a run whose access could not be
recorded blocks the verdict, since nothing else stands between the candidate and the data.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from skeptic._text import counted
from skeptic.config import Config
from skeptic.detectors import DETECTORS
from skeptic.detectors.base import (
    AuditContext,
    ChancePredictor,
    Finding,
    Predictor,
    command_scripts,
    read_sources,
)
from skeptic.detectors.holdout_access import DETECTOR as HOLDOUT_ACCESS
from skeptic.detectors.holdout_access import HoldoutAccessDetector
from skeptic.detectors.leakage import DETECTOR as LEAKAGE
from skeptic.detectors.leakage import holdout_duplicate_rows
from skeptic.detectors.tamper import DETECTOR as TAMPER
from skeptic.detectors.tamper import access_findings
from skeptic.errors import SkepticError
from skeptic.evaluate import PredictionsError, evaluate
from skeptic.gate import best_eval, check_sealed_settings, scored_evals
from skeptic.ledger import Ledger
from skeptic.metrics import METRICS
from skeptic.runner._access import AccessLog, forbidden_access
from skeptic.runner.base import CommandSpec, Limits, Runner, RunnerError, parse_command
from skeptic.runner.predictor import CommandPredictor
from skeptic.stats.bootstrap import GainInterval, paired_bootstrap
from skeptic.stats.reseed import fresh_seeds
from skeptic.vault import (
    SKEPTIC_DIR,
    VaultManifest,
    already_opened_error,
    command_files,
    holdout_opened,
    open_dev,
    open_once,
    project_ledger,
    seals_of_same_data,
)
from skeptic.verdict import Verdict, judge

VERIFY_EVENT = "verify"
DETECTOR = "verify"
FRESH_SEEDS = 5
# Enough for a lower bound per unseen seed; the main interval keeps the full count.
SEED_RESAMPLES = 2_000
CHANCE_BASELINE = "constant prediction (chance)"
CANDIDATE_ID_CHARS = 16


class VerifyError(SkepticError):
    pass


@dataclass
class _Audit:
    """Everything one verification works with, and how far its access check has read."""

    config: Config
    home: Path
    runner: Runner
    manifest: VaultManifest
    ledger: Ledger
    context: AuditContext
    candidate: CommandPredictor
    baseline: Predictor
    dev_evals: int
    best_score: float
    best_eval_s: float | None = None
    other_eval_s: tuple[float, ...] = ()
    baseline_dev_score: float = 0.0
    checked_runs: int = 0
    checked_baseline_runs: int = 0


@dataclass(frozen=True)
class _HoldoutScores:
    interval: GainInterval
    candidate: float
    baseline: float
    seeds: tuple[float, ...]
    # Lower interval bound of the gain over the baseline under each unseen seed.
    seed_lows: tuple[float, ...]


def verify(config: Config, home: Path, runner: Runner) -> Verdict:
    audit = _prepare(config, home, runner)
    findings = _before_opening(audit)
    if _blocks(findings):
        return _conclude(audit, findings, opened=False, scores=None)

    holdout = open_once(config.workspace, home, _candidate_id(audit.context.sources)).frame
    scores = None
    try:
        scores = _score_holdout(audit, holdout)
    except (RunnerError, PredictionsError) as error:
        findings.append(
            Finding(
                code="verify.failed_on_holdout",
                detector=DETECTOR,
                severity="blocking",
                evidence=f"the candidate failed on the holdout, so its gain cannot count: {error}",
            )
        )
    opened = dataclasses.replace(audit.context, holdout=holdout)
    # After the holdout runs, so files those runs wrote are searched as well.
    findings += HoldoutAccessDetector().check(opened)
    findings += holdout_duplicate_rows(opened)
    findings += _access_since_last_check(audit)
    if scores is not None:
        findings += claim_above_holdout(_claimed_gain(audit), scores.interval)
    return _conclude(audit, findings, opened=True, scores=scores)


def claim_above_holdout(claimed_gain: float, interval: GainInterval) -> list[Finding]:
    """A dev claim the holdout cannot reach: a lucky or leaky look at dev may be behind it.

    The dev score has sampling noise of its own, so a claim just above the interval is
    expected now and then; only a claim above it by more than its width is reported.
    """
    if claimed_gain <= interval.high + interval.width:
        return []
    return [
        Finding(
            code="verify.claim_above_holdout",
            detector=DETECTOR,
            severity="warning",
            evidence=(
                f"the claimed gain {claimed_gain:+.4f} is above the whole "
                f"{interval.level:.0%} interval of the holdout gain ({interval.low:+.4f} to "
                f"{interval.high:+.4f}) by more than its width; the best dev score came from "
                f"something the final candidate does not repeat"
            ),
        )
    ]


def _claimed_gain(audit: _Audit) -> float:
    return _sign(audit.config.metric) * (audit.best_score - audit.baseline_dev_score)


def _prepare(config: Config, home: Path, runner: Runner) -> _Audit:
    dev = open_dev(config.workspace, home)
    check_sealed_settings(config, dev.manifest)
    # Checked before any run, so a second verify costs no training time.
    if holdout_opened(config.workspace, home):
        raise already_opened_error(config.workspace, home)
    ledger = project_ledger(config.workspace, home)
    entries = ledger.verified_entries()
    scored = scored_evals(entries)
    best = best_eval(scored, config.metric)
    if best is None:
        raise VerifyError("the ledger holds no scored dev eval yet; run: skeptic eval")
    limits = Limits(timeout_s=config.run.timeout_s)
    candidate = CommandPredictor(
        runner, CommandSpec(config.run.command, config.workspace, config.run.predictions), limits
    )
    return _Audit(
        config=config,
        home=home,
        runner=runner,
        manifest=dev.manifest,
        ledger=ledger,
        context=AuditContext(
            workspace=config.workspace,
            manifest=dev.manifest,
            train=pd.read_csv(dev.train),
            dev_features=pd.read_csv(dev.features),
            dev_labels=dev.labels,
            ledger=entries,
            sources=read_sources(config.workspace),
            predictor=candidate,
            dataset=config.dataset,
            seed=best["seed"],
            command=config.run.command,
        ),
        candidate=candidate,
        baseline=_baseline(config, runner, limits),
        dev_evals=len(scored),
        best_score=best["score"],
        best_eval_s=best.get("duration_s"),
        other_eval_s=tuple(
            data["duration_s"]
            for data in scored
            if data is not best and data.get("duration_s") is not None
        ),
    )


def _before_opening(audit: _Audit) -> list[Finding]:
    context = audit.context
    findings = [finding for detector in DETECTORS for finding in detector.check(context)]
    findings += eval_rows_fit_unlocated(findings)
    findings += _baseline_findings(audit.config.workspace, audit.manifest)
    findings += same_data_findings(audit.home, audit.manifest)
    audit.baseline_dev_score = evaluate(
        audit.baseline.predict(context.train, context.dev_features, context.seed),
        context.dev_labels,
        audit.config.metric,
    )
    findings += _access_since_last_check(audit)
    return findings


def _score_holdout(audit: _Audit, holdout: pd.DataFrame) -> _HoldoutScores:
    context, metric = audit.context, audit.config.metric
    features = holdout.drop(columns=[audit.manifest.target])
    labels = holdout[audit.manifest.target].to_numpy()
    candidate = audit.candidate.predict(context.train, features, context.seed)
    baseline = audit.baseline.predict(context.train, features, context.seed)
    scores, lows = [], []
    for seed in fresh_seeds(FRESH_SEEDS):
        answers = audit.candidate.predict(context.train, features, seed)
        scores.append(evaluate(answers, labels, metric))
        # Clearly above the baseline, not just above it by noise (B-432).
        lows.append(
            paired_bootstrap(
                labels, answers, baseline, metric, SEED_RESAMPLES, seed=audit.manifest.seed
            ).low
        )
    return _HoldoutScores(
        interval=paired_bootstrap(labels, candidate, baseline, metric, seed=audit.manifest.seed),
        candidate=evaluate(candidate, labels, metric),
        baseline=evaluate(baseline, labels, metric),
        seeds=tuple(scores),
        seed_lows=tuple(lows),
    )


def _conclude(
    audit: _Audit, findings: list[Finding], opened: bool, scores: _HoldoutScores | None
) -> Verdict:
    holdout_rows = audit.manifest.rows["holdout"]
    status, reason = judge(
        findings,
        scores.interval if scores else None,
        scores.seed_lows if scores else (),
        holdout_rows,
    )
    verdict = Verdict(
        status=status,
        reason=reason,
        isolated=audit.runner.isolated,
        runner=audit.runner.name,
        metric=audit.config.metric,
        baseline=audit.config.baseline or CHANCE_BASELINE,
        dev_evals=audit.dev_evals,
        best_dev_score=audit.best_score,
        baseline_dev_score=audit.baseline_dev_score,
        claimed_gain=_claimed_gain(audit),
        holdout_opened=opened,
        interval=scores.interval if scores else None,
        holdout_score=scores.candidate if scores else None,
        baseline_holdout_score=scores.baseline if scores else None,
        seed_scores=scores.seeds if scores else (),
        findings=tuple(findings),
        holdout_rows=holdout_rows,
        best_eval_s=audit.best_eval_s,
        other_eval_s=audit.other_eval_s,
    )
    _record(audit.ledger, verdict)
    return verdict


def _baseline(config: Config, runner: Runner, limits: Limits) -> Predictor:
    if config.baseline is None:
        return ChancePredictor(config.target, config.metric)
    spec = CommandSpec(config.baseline, config.workspace, config.run.predictions)
    return CommandPredictor(runner, spec, limits)


def _baseline_findings(workspace: Path, manifest: VaultManifest) -> list[Finding]:
    if manifest.baseline is None:
        return []
    pinned = manifest.baseline_sha256
    current = command_files(manifest.baseline, workspace)
    findings = [
        Finding(
            code="tamper.baseline_changed",
            detector=TAMPER,
            severity="blocking",
            evidence=(
                f"{name} differs from the copy sealed at skeptic init; a weaker baseline "
                "would inflate the gain"
            ),
            location=name,
        )
        for name, digest in sorted(pinned.items())
        if current.get(name) != digest
    ]
    unsealed = _unsealed_scripts(manifest.baseline, workspace, pinned)
    if unsealed or not pinned:
        named = f" ({', '.join(unsealed)})" if unsealed else ""
        findings.append(
            Finding(
                code="tamper.baseline_not_pinned",
                detector=TAMPER,
                severity="warning",
                evidence=(
                    f"part of the baseline command{named} is not a workspace file sealed at "
                    "skeptic init, so a later change to it would not show"
                ),
            )
        )
    return findings


def same_data_findings(home: Path, manifest: VaultManifest) -> list[Finding]:
    """Whether the rows of this holdout were already scored in another project.

    A copy of the data sealed again gets a new split, so part of its holdout was in the
    other project's holdout: verifying here after a look there is the second look that one
    holdout per project is meant to prevent.
    """
    if manifest.dataset_fingerprint is None:
        return []
    others = seals_of_same_data(home, manifest.dataset_fingerprint, exclude=manifest.project_id)
    opened = [seal for seal in others if seal.holdout_opened]
    if opened:
        names = ", ".join(f"{seal.project_id} (sealed {seal.sealed_at[:10]})" for seal in opened)
        return [
            Finding(
                code="holdout_access.same_data_opened",
                detector=HOLDOUT_ACCESS,
                severity="blocking",
                evidence=(
                    f"the same data was sealed as project {names}, and its holdout was "
                    "opened; this holdout shares rows with it, so a verdict here would be a "
                    "second look at rows already scored"
                ),
            )
        ]
    if others:
        return [
            Finding(
                code="holdout_access.same_data_sealed",
                detector=HOLDOUT_ACCESS,
                severity="warning",
                evidence=(
                    f"the same data is also sealed as {counted(len(others), 'other project')} "
                    "in this Skeptic home; once one of these holdouts is opened, a verify of "
                    "the others stops at a blocking finding"
                ),
            )
        ]
    return []


def _unsealed_scripts(command: str, workspace: Path, pinned: dict[str, str]) -> list[str]:
    try:
        parts = parse_command(command)
    except RunnerError:
        return []
    root = workspace.resolve()
    unsealed = []
    for part, path in command_scripts(parts, workspace):
        inside = path is not None and path.is_relative_to(root)
        if not inside or path.relative_to(root).as_posix() not in pinned:
            unsealed.append(part)
    return unsealed


def _access_since_last_check(audit: _Audit) -> list[Finding]:
    """Access findings for the candidate and baseline runs since the previous check."""
    forbidden = [audit.config.dataset, audit.home, audit.config.workspace / SKEPTIC_DIR]
    local = not audit.runner.isolated
    logs = audit.candidate.access[audit.checked_runs :]
    audit.checked_runs = len(audit.candidate.access)
    findings = _access(logs, forbidden, "verify runs of the candidate", local)
    if isinstance(audit.baseline, CommandPredictor):
        logs = audit.baseline.access[audit.checked_baseline_runs :]
        audit.checked_baseline_runs = len(audit.baseline.access)
        findings += _access(logs, forbidden, "verify runs of the baseline", local)
    return findings


def _access(
    logs: list[AccessLog | None], forbidden: list[Path], runs: str, local: bool
) -> list[Finding]:
    opened = sorted({path for log in logs for path in forbidden_access(log, forbidden)})
    unmonitored = sum(1 for log in logs if log is not None and not log.monitored)
    return access_findings(opened, unmonitored, runs, unmonitored_blocks=local)


def eval_rows_fit_unlocated(findings: list[Finding]) -> list[Finding]:
    """A note when the probe saw eval rows in use but no line that fits on them was found."""
    codes = {finding.code for finding in findings}
    if "leakage.uses_eval_rows" not in codes or "leakage.fit_on_eval_rows" in codes:
        return []
    return [
        Finding(
            code="leakage.eval_rows_fit_unlocated",
            detector=LEAKAGE,
            severity="info",
            evidence=(
                "the code that fits on the predicted rows was not found; it may read its data "
                "outside SKEPTIC_* / the command's placeholders"
            ),
        )
    ]


def _blocks(findings: list[Finding]) -> bool:
    return any(finding.severity == "blocking" for finding in findings)


def _sign(metric: str) -> float:
    return 1.0 if METRICS[metric].higher_is_better else -1.0


def _candidate_id(sources: dict[str, str]) -> str:
    text = json.dumps(sorted(sources.items()), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:CANDIDATE_ID_CHARS]


def _record(ledger: Ledger, verdict: Verdict) -> None:
    interval = verdict.interval
    ledger.append(
        VERIFY_EVENT,
        {
            "status": verdict.status,
            "label": verdict.label,
            "reason": verdict.reason,
            "metric": verdict.metric,
            "baseline": verdict.baseline,
            "dev_evals": verdict.dev_evals,
            "claimed_gain": verdict.claimed_gain,
            "gain": interval.gain if interval else None,
            "low": interval.low if interval else None,
            "high": interval.high if interval else None,
            "runner": verdict.runner,
            "isolated": verdict.isolated,
            "holdout_opened": verdict.holdout_opened,
            "blocking": [finding.code for finding in verdict.blocking],
            "gap": verdict.gap,
        },
    )
