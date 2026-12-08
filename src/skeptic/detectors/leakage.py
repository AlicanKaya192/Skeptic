"""Information that reaches the model from outside its training rows.

Code that opens the raw dataset reads the holdout with it (blocking). A model whose
predictions for a row change when other rows are added to the set it predicts has fitted
something on those rows, such as a scaler on all the data (warning). Rows shared by train
and dev or holdout, and a column that alone gives away the target, come from the user's
data rather than from the agent, so they are warnings (plan §16.5).
"""

import re
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from skeptic._text import counted, share
from skeptic.config import CONFIG_FILENAME
from skeptic.detectors.base import (
    AuditContext,
    Finding,
    SourceContext,
    identifies_rows,
    same_share,
    string_literals,
)
from skeptic.evaluate import PredictionsError
from skeptic.metrics import METRICS
from skeptic.runner.base import RunnerError

DETECTOR = "leakage"
SAME_PREDICTION_SHARE = 0.99
PROXY_LIMIT = 0.99
# A text column with few values that sorts the target this well is usually a status recorded
# after the outcome; honest columns in the demo data stay below 0.77.
STATUS_PROXY_LIMIT = 0.85
STATUS_VALUES = 20
# A column is scored on the training rows where it is known; on fewer rows than this a
# column can sort the target by chance, so it gets no strength.
MIN_KNOWN_ROWS = 20
# skeptic init names at most this many columns at least this strong, so the user can check
# whether any of them is recorded after the outcome.
HINT_STRENGTH = 0.70
HINT_COLUMNS = 3
PROBE_SCALE = 1000.0
PROBE_SHIFT = 100.0
TIME_PARSE_SHARE = 0.9
# A year, or a numeric date such as 01/02/24: month or day names alone are categories.
YEAR_PATTERN = r"\d{4}|\d{1,2}[/.-]\d{1,2}[/.-]\d{2}"
# id as a word at the end of a name: id, customer_id, Order ID, userId; not paid or acid.
ID_NAME = re.compile(r"(?:^|[\s_-])[iI][dD]$|[a-z0-9](?:Id|ID)$")
# What a random split leaks when it ignores the column each split setting names.
SPLIT_RISKS = {
    "time_column": "later rows teach earlier ones",
    "group_column": "one group sits in two parts",
}


class LeakageDetector:
    name = DETECTOR

    def check(self, context: AuditContext) -> list[Finding]:
        return [
            *source_findings(context),
            *_uses_eval_rows(context),
            *_duplicate_rows(context),
            *_target_proxies(context),
            *_split_columns_not_used(context),
        ]


def source_findings(context: AuditContext | SourceContext) -> list[Finding]:
    """The findings of this detector that come from reading the code alone."""
    return [*_raw_dataset_reads(context), *_paths_out_of_bounds(context)]


def _raw_dataset_reads(context: AuditContext | SourceContext) -> list[Finding]:
    if context.dataset is None:
        return []
    dataset = context.dataset.resolve()
    return [
        Finding(
            code="leakage.reads_raw_dataset",
            detector=DETECTOR,
            severity="blocking",
            evidence=f"the code names the raw dataset {dataset}, which holds the holdout rows",
            location=f"{path}:{line}",
        )
        for path, line, text in string_literals(context.sources)
        if _points_to(text, dataset, context.workspace)
    ]


def _paths_out_of_bounds(context: AuditContext | SourceContext) -> list[Finding]:
    """Skeptic's config names the raw data; a path leaving the workspace may reach it too."""
    findings = []
    for path, line, text in string_literals(context.sources):
        if CONFIG_FILENAME in text:
            code, evidence = "reads_skeptic_config", f"the code opens {CONFIG_FILENAME}"
        elif _leaves_workspace(text, context):
            code, evidence = "path_outside_workspace", f"the path {text!r} leaves the workspace"
        else:
            continue
        findings.append(
            Finding(
                code=f"leakage.{code}",
                detector=DETECTOR,
                severity="warning",
                evidence=f"{evidence}; static checks cannot follow paths built at run time",
                location=f"{path}:{line}",
            )
        )
    return findings


def _leaves_workspace(text: str, context: AuditContext | SourceContext) -> bool:
    if not text.startswith("..") or "\n" in text:
        return False
    target = (context.workspace / text).resolve()
    raw = context.dataset.resolve() if context.dataset else None
    return target != raw and not target.is_relative_to(context.workspace.resolve())


def _points_to(text: str, target: Path, workspace: Path) -> bool:
    if not text or "\n" in text or len(text) > 1000:
        return False
    try:
        candidate = Path(text)
        return (candidate if candidate.is_absolute() else workspace / candidate).resolve() == target
    except (OSError, ValueError):
        return False


def _uses_eval_rows(context: AuditContext) -> list[Finding]:
    features = context.dev_features
    extended = pd.concat([features, _probe_rows(features)], ignore_index=True)
    try:
        predictions = context.predictor.predict(context.train, extended, context.seed)
    except (RunnerError, PredictionsError) as error:
        return [
            Finding(
                code="leakage.probe_failed",
                detector=DETECTOR,
                severity="info",
                evidence=f"the run with probe rows failed, so this check was skipped: {error}",
            )
        ]
    unchanged = same_share(predictions[: len(features)], context.dev_predictions)
    if unchanged >= SAME_PREDICTION_SHARE:
        return []
    return [
        Finding(
            code="leakage.uses_eval_rows",
            detector=DETECTOR,
            severity="warning",
            evidence=(
                f"adding unrelated rows to the set to predict changed {1 - unchanged:.0%} of "
                "the predictions for the original rows: the run fits something on the rows it "
                "predicts (such as a scaler on all data), or it is not deterministic for a seed"
            ),
        )
    ]


def _probe_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Copies of the rows that move any statistic fitted on the rows to predict.

    Decimal columns are moved far away or collapsed; whole-number columns, which are often
    category codes, only get values they already hold. Limits: the whole-number probe moves
    a pooled mean or median but catches a scaler (mean and spread together) only weakly, and
    it cannot move a pooled minimum or maximum, since every value it writes already exists.
    """
    probe = features.copy()
    _probe_decimal(probe)
    _probe_whole(probe)
    return probe


def _probe_decimal(probe: pd.DataFrame) -> None:
    """Push every other decimal column far away, which widens its spread, and set the rest
    to their mean, which narrows it. Changing all columns alike would keep ratios such as
    relative feature scales, and with them the predictions.
    """
    for index, name in enumerate(probe.select_dtypes("float").columns):
        column = probe[name]
        probe[name] = column * PROBE_SCALE + PROBE_SHIFT if index % 2 == 0 else column.mean()


def _probe_whole(probe: pd.DataFrame) -> None:
    """Give every other whole-number column its largest value, which moves a pooled mean and
    median and widens its spread, and the rest their median, which narrows it (and leaves
    their own pooled median where it was). Giving the rest their smallest value instead
    would widen both alike and keep the ratio of their scales. Unseen codes would only crash
    a run, so no value is invented.
    """
    for index, name in enumerate(probe.select_dtypes("integer").columns):
        present = np.sort(probe[name].dropna().to_numpy())
        if len(present):
            probe[name] = present[-1] if index % 2 == 0 else present[(len(present) - 1) // 2]


def holdout_duplicate_rows(context: AuditContext) -> list[Finding]:
    """The holdout half of the duplicate check, for once the holdout has been opened."""
    return _duplicate_rows(context, parts=("holdout",))


def _duplicate_rows(
    context: AuditContext, parts: tuple[str, ...] = ("dev", "holdout")
) -> list[Finding]:
    columns = comparable_columns(context.train, context.dev_features.columns)
    if not columns:
        return []
    seen = set(row_keys(context.train, columns))
    frames = {"dev": context.dev_features, "holdout": context.holdout}
    findings = []
    for part in parts:
        frame = frames[part]
        if frame is None:
            continue
        shared = int(row_keys(frame, columns).isin(seen).sum())
        if shared:
            findings.append(
                Finding(
                    code="leakage.duplicate_rows",
                    detector=DETECTOR,
                    severity="warning",
                    evidence=(
                        f"same features as a training row: {counted(shared, f'{part} row')} "
                        f"({share(shared / len(frame))}); if they are copies of one record, "
                        "scores on them measure recall, not skill"
                    ),
                )
            )
    return findings


def comparable_columns(frame: pd.DataFrame, names: Iterable[str]) -> list[str]:
    """The columns that can make two rows alike; an id differs on every row, so it is left out."""
    return [name for name in names if not identifies_rows(frame[name])]


def row_keys(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """One hash per row of ``columns``: rows with the same values share a key."""
    return pd.util.hash_pandas_object(frame[columns], index=False)


def strongest_columns(train: pd.DataFrame, target: str) -> list[tuple[str, float]]:
    """The columns that alone predict the target best on these rows, strongest first.

    For the hint ``skeptic init`` prints from the training rows before sealing; it is not a
    finding.
    """
    labels = train[target]
    strengths = [
        (name, _column_strength(train[name], labels)) for name in train.columns.drop(target)
    ]
    strong = [
        (name, strength)
        for name, strength in strengths
        if strength is not None and strength >= HINT_STRENGTH
    ]
    return sorted(strong, key=lambda item: item[1], reverse=True)[:HINT_COLUMNS]


def _column_strength(column: pd.Series, labels: pd.Series) -> float | None:
    """How well one column alone predicts the target on the rows where both are known.

    None for ids, constants, free text and columns known on too few rows.
    """
    if identifies_rows(column):
        return None
    known = column.notna() & labels.notna()
    column, labels = column[known], labels[known]
    if len(column) < MIN_KNOWN_ROWS or column.nunique() < 2:
        return None
    if pd.api.types.is_numeric_dtype(column):
        strength = _strength(column.to_numpy(dtype=float), labels.to_numpy())
    elif column.nunique() <= STATUS_VALUES:
        strength = _status_strength(column, labels)
    else:
        return None
    return strength if strength is not None and np.isfinite(strength) else None


def _target_proxies(context: AuditContext) -> list[Finding]:
    labels = context.train[context.target]
    findings = []
    for name in context.dev_features.columns:
        column = context.train[name]
        strength = _column_strength(column, labels)
        numeric = pd.api.types.is_numeric_dtype(column)
        if strength is None or strength < (PROXY_LIMIT if numeric else STATUS_PROXY_LIMIT):
            continue
        if numeric:
            what = (
                f"alone separates the target on the training rows (strength "
                f"{strength:.3f}); it may be derived from the target"
            )
        else:
            what = (
                f"alone predicts the target on the training rows (strength "
                f"{strength:.3f}); check that it is known before the outcome, not "
                f"recorded after it"
            )
        findings.append(_proxy(name, what))
    return findings


def _proxy(name: str, what: str) -> Finding:
    return Finding(
        code="leakage.target_proxy",
        detector=DETECTOR,
        severity="warning",
        evidence=f"column '{name}' {what}",
    )


def _status_strength(column: pd.Series, labels: pd.Series) -> float | None:
    """A text column scored by the target rate of each of its values on the training rows."""
    if labels.nunique() != 2:
        return None
    positive = (labels == sorted(labels.unique())[-1]).astype(float)
    rates = column.map(positive.groupby(column).mean()).fillna(positive.mean())
    return _strength(rates.to_numpy(dtype=float), positive.to_numpy())


def _strength(values: np.ndarray, labels: np.ndarray) -> float | None:
    """How well one column predicts the target: ROC AUC for two classes, |r| for numbers."""
    classes = np.unique(labels)
    if len(classes) == 2:
        auc = METRICS["roc_auc"].compute((labels == classes[1]).astype(float), values)
        return max(auc, 1 - auc)
    if pd.api.types.is_numeric_dtype(labels) and np.std(labels) > 0:
        return float(abs(np.corrcoef(values, labels.astype(float))[0, 1]))
    return None


def _split_columns_not_used(context: AuditContext) -> list[Finding]:
    """A date or a repeating id the random split ignored: the future or a group can leak."""
    sealed = next((e["data"] for e in context.ledger if e.get("event") == "vault_sealed"), {})
    if sealed.get("time_column") or sealed.get("group_column"):
        return []
    findings = []
    for name in context.dev_features.columns:
        column = context.train[name]
        if looks_like_time(column):
            code, setting = "time_column_not_used", "time_column"
        elif looks_like_group(name, column):
            code, setting = "group_column_not_used", "group_column"
        else:
            continue
        findings.append(
            Finding(
                code=f"leakage.{code}",
                detector=DETECTOR,
                severity="warning",
                evidence=(
                    f"column '{name}' was split at random, so {SPLIT_RISKS[setting]}; seal a "
                    f'new project with split.{setting} = "{name}" to keep the parts apart'
                ),
            )
        )
    return findings


def looks_like_time(column: pd.Series) -> bool:
    """Dates, or text that mostly reads as dates."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return True
    textual = pd.api.types.is_object_dtype(column) or pd.api.types.is_string_dtype(column)
    if not textual or column.nunique() < 2:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(column, errors="coerce", format="mixed")
    dated = parsed.notna() & column.astype(str).str.contains(YEAR_PATTERN)
    return bool(dated.mean() >= TIME_PARSE_SHARE)


def looks_like_group(name: str, column: pd.Series) -> bool:
    """An id that repeats: rows that belong together, such as one customer's orders."""
    repeats = 1 < column.nunique() < len(column)
    return bool(ID_NAME.search(name)) and repeats and not identifies_rows(column)
