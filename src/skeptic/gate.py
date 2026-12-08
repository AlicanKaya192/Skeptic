"""``skeptic eval``: the only place a candidate gets a dev score.

The candidate's own command produces predictions; Skeptic scores them in its own process
against dev labels the candidate never sees, and records every attempt in the ledger so
the number of looks at the dev set is known when the final gain is judged.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from skeptic._files import file_state
from skeptic.config import Config, ConfigError, gap_span
from skeptic.evaluate import PredictionsError, evaluate, read_predictions
from skeptic.runner._access import forbidden_access
from skeptic.runner.base import CommandSpec, Limits, Runner, RunResult
from skeptic.runner.predictor import staged_rows
from skeptic.vault import SKEPTIC_DIR, VaultManifest, open_dev, project_ledger

DEFAULT_SEED = 0
EVAL_EVENT = "eval"
SCORED = "ok"


@dataclass(frozen=True)
class EvalOutcome:
    status: str
    metric: str
    score: float | None
    number: int | None
    run: RunResult
    problem: str | None
    forbidden_access: list[str]


def run_dev_eval(config: Config, home: Path, runner: Runner, seed: int) -> EvalOutcome:
    dev = open_dev(config.workspace, home)
    check_sealed_settings(config, dev.manifest)
    ledger = project_ledger(config.workspace, home)
    # Checked before the run so a broken ledger costs no training time; append and
    # verified_entries check again, since the candidate can reach the ledger while it runs.
    ledger.verified_entries()

    predictions = config.run.predictions
    before = file_state(predictions)
    # Staged like every audit run, so the candidate cannot tell the two apart by path.
    with staged_rows(pd.read_csv(dev.train), pd.read_csv(dev.features)) as rows:
        result = runner.run(
            CommandSpec(config.run.command, config.workspace, predictions),
            rows,
            seed,
            Limits(timeout_s=config.run.timeout_s),
        )
    status, score, problem = result.status, None, None
    if result.status == SCORED:
        try:
            if file_state(predictions) == before:
                raise PredictionsError(f"predictions file {predictions} was not written by the run")
            values = read_predictions(predictions, rows=len(dev.labels))
            score = evaluate(values, dev.labels, config.metric)
        except PredictionsError as error:
            status, problem = "bad_predictions", str(error)

    forbidden = forbidden_access(
        result.access, [config.dataset, home, config.workspace / SKEPTIC_DIR]
    )
    ledger.append(
        EVAL_EVENT,
        {
            "split": "dev",
            "status": status,
            "metric": config.metric,
            "score": score,
            "seed": seed,
            "command": config.run.command,
            "runner": runner.name,
            "isolated": runner.isolated,
            "exit_code": result.exit_code,
            "duration_s": round(result.duration_s, 3),
            "access_monitored": result.access.monitored if result.access else None,
            "forbidden_access": forbidden,
        },
    )
    number = _scored_evals(ledger.verified_entries()) if status == SCORED else None
    return EvalOutcome(status, config.metric, score, number, result, problem, forbidden)


def check_sealed_settings(config: Config, manifest: VaultManifest) -> None:
    """Refuse settings changed after ``skeptic init``; the agent could edit skeptic.toml."""
    if config.metric != manifest.metric:
        raise ConfigError(
            f"eval.metric is {config.metric} but the project was sealed with "
            f"{manifest.metric}; scores are only comparable under one metric"
        )
    if config.pretrained != manifest.pretrained:
        raise ConfigError(
            f"eval.pretrained is {str(config.pretrained).lower()} but the project was sealed "
            f"with pretrained = {str(manifest.pretrained).lower()}; it is fixed at seal"
        )
    if config.baseline != manifest.baseline:
        raise ConfigError(
            f"verify.baseline is {_describe(config.baseline)} but the project was sealed with "
            f"{_describe(manifest.baseline)}; it is fixed at seal"
        )
    if set(config.known_after) != set(manifest.known_after):
        raise ConfigError(
            f"data.known_after is {sorted(config.known_after)} but the project was sealed with "
            f"{sorted(manifest.known_after)}; it is fixed at seal"
        )
    if not _same_gap(config.split.gap, manifest.gap):
        raise ConfigError(
            f"split.gap is {_describe_gap(config.split.gap)} but the project was sealed with "
            f"{_describe_gap(manifest.gap)}; it is fixed at seal"
        )


def _describe(baseline: str | None) -> str:
    return "no baseline" if baseline is None else repr(baseline)


def _same_gap(configured: str | None, sealed: str | None) -> bool:
    # "7D" and "7 days" are one span; a manifest sealed before split.gap holds None.
    if configured is None or sealed is None:
        return configured == sealed
    span = gap_span(configured)
    return span is not None and span == gap_span(sealed)


def _describe_gap(gap: str | None) -> str:
    return "no gap" if gap is None else repr(gap)


def _scored_evals(entries: list[dict[str, object]]) -> int:
    return sum(
        1
        for entry in entries
        if entry.get("event") == EVAL_EVENT and entry["data"].get("status") == SCORED
    )
