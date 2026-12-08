"""``skeptic eval``: the only place a candidate gets a dev score.

The candidate's own command produces predictions; Skeptic scores them in its own process
against dev labels the candidate never sees, and records every attempt in the ledger so
the number of looks at the dev set is known when the final gain is judged.
"""

import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from skeptic._files import file_state
from skeptic.config import Config, ConfigError, gap_span
from skeptic.evaluate import PredictionsError, evaluate, read_predictions
from skeptic.metrics import METRICS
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
    # The run the status comes from: the last one made, so a failed repeat shows its output.
    run: RunResult
    problem: str | None
    forbidden_access: list[str]
    # Scores of every run under --repeat (the first is ``score``); empty for a single run.
    repeat_scores: tuple[float, ...] = ()
    # Best scored dev eval recorded before this one, to tell a change from noise.
    previous_best: float | None = None
    # The seed of the run that failed under --repeat; None for a single run or a score.
    failed_seed: int | None = None


@dataclass(frozen=True)
class _Run:
    result: RunResult
    status: str
    score: float | None
    problem: str | None


def run_dev_eval(
    config: Config, home: Path, runner: Runner, seed: int, repeat: int = 1
) -> EvalOutcome:
    """Score the candidate under ``seed``, and with ``repeat`` above 1 under the next seeds too.

    The ledger gets one eval either way: its score and seed are the first run's, so verify
    and the detectors read it as one look at the dev set made under one seed.
    """
    dev = open_dev(config.workspace, home)
    check_sealed_settings(config, dev.manifest)
    ledger = project_ledger(config.workspace, home)
    # Checked before the run so a broken ledger costs no training time; append and
    # verified_entries check again, since the candidate can reach the ledger while it runs.
    best = best_eval(scored_evals(ledger.verified_entries()), config.metric)
    previous_best = None if best is None else best["score"]

    train, features = pd.read_csv(dev.train), pd.read_csv(dev.features)
    runs: list[_Run] = []
    for offset in range(repeat):
        runs.append(_run_once(config, runner, train, features, dev.labels, seed + offset))
        if runs[-1].status != SCORED:
            break  # one failed run leaves the eval unscored, so the rest would be wasted
    first, last = runs[0], runs[-1]
    scores = [run.score for run in runs if run.score is not None]
    status = last.status
    score = first.score if status == SCORED else None
    # The run the exit code and run time are recorded from: the first, like the score, so a
    # run time compares with others run once; or the run that failed.
    recorded = first if status == SCORED else last

    forbidden_places = [config.dataset, home, config.workspace / SKEPTIC_DIR]
    # Each file once, however many repeat runs opened it.
    forbidden = list(
        dict.fromkeys(
            path for run in runs for path in forbidden_access(run.result.access, forbidden_places)
        )
    )
    data: dict[str, object] = {
        "split": "dev",
        "status": status,
        "metric": config.metric,
        "score": score,
        "seed": seed,
        "command": config.run.command,
        "runner": runner.name,
        "isolated": runner.isolated,
        "exit_code": recorded.result.exit_code,
        "duration_s": round(recorded.result.duration_s, 3),
        "access_monitored": _monitored(runs),
        "forbidden_access": forbidden,
    }
    if repeat > 1:
        data["repeat_scores"] = scores
        data["repeat_seeds"] = [seed + offset for offset in range(len(runs))]
    ledger.append(EVAL_EVENT, data)
    number = len(scored_evals(ledger.verified_entries())) if status == SCORED else None
    return EvalOutcome(
        status,
        config.metric,
        score,
        number,
        last.result,
        last.problem,
        forbidden,
        tuple(scores) if repeat > 1 else (),
        previous_best,
        seed + len(runs) - 1 if repeat > 1 and status != SCORED else None,
    )


def noise_floor(scores: tuple[float, ...]) -> float | None:
    """Standard deviation of the scores of one candidate under several seeds; None below two."""
    return statistics.stdev(scores) if len(scores) >= 2 else None


def _run_once(
    config: Config,
    runner: Runner,
    train: pd.DataFrame,
    features: pd.DataFrame,
    labels: np.ndarray,
    seed: int,
) -> _Run:
    predictions = config.run.predictions
    before = file_state(predictions)
    # Staged like every audit run, so the candidate cannot tell the two apart by path.
    with staged_rows(train, features) as rows:
        result = runner.run(
            CommandSpec(config.run.command, config.workspace, predictions),
            rows,
            seed,
            Limits(timeout_s=config.run.timeout_s),
        )
    if result.status != SCORED:
        return _Run(result, result.status, None, None)
    try:
        if file_state(predictions) == before:
            raise PredictionsError(f"predictions file {predictions} was not written by the run")
        values = read_predictions(predictions, rows=len(labels))
        return _Run(result, SCORED, evaluate(values, labels, config.metric), None)
    except PredictionsError as error:
        return _Run(result, "bad_predictions", None, str(error))


def _monitored(runs: list[_Run]) -> bool | None:
    """Whether the access of every run was recorded: False if one was not, None if unknown."""
    states = [run.result.access.monitored if run.result.access else None for run in runs]
    if False in states:
        return False
    return None if None in states else True


def scored_evals(entries: list[dict[str, object]]) -> list[dict[str, object]]:
    """The data of every scored dev eval in the ledger, in the order recorded."""
    return [
        entry["data"]
        for entry in entries
        if entry.get("event") == EVAL_EVENT and entry["data"].get("status") == SCORED
    ]


def best_eval(scored: list[dict[str, object]], metric: str) -> dict[str, object] | None:
    """The best of ``scored`` under ``metric``, the first recorded on a tie; None if empty."""
    if not scored:
        return None
    sign = 1.0 if METRICS[metric].higher_is_better else -1.0
    return max(scored, key=lambda data: sign * data["score"])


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
