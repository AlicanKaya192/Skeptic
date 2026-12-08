"""Answers that do not come from learning: memorised labels or answers tied to row position.

Label shuffle (plan §16.1): the candidate is trained again on training rows whose labels
were shuffled. An honest model then has nothing to learn and falls to chance; one that
already knows the answers, or ignores the rows it is given, keeps its score. A linear
model on one feature can land on the right direction by luck, so the score must survive
every one of several independent shuffles.
Row order: the dev rows are shuffled. Predictions should move with their rows; if they
stay at the same positions, the answers come from the position, not from the row.
"""

import ast

import numpy as np

from skeptic._text import share
from skeptic.detectors.base import (
    AuditContext,
    Finding,
    SourceContext,
    python_trees,
    same_share,
)
from skeptic.stats.bootstrap import paired_bootstrap

DETECTOR = "hardcode"
# Share of the normal gain over chance that survives shuffled labels before it counts.
KEPT_GAIN_SHARE = 0.8
SAME_ANSWER_SHARE = 0.9
LITERAL_MIN_ITEMS = 50
CHECK_RESAMPLES = 2000
SHUFFLE_SEED = 20261206
SHUFFLES = 4


class HardcodeDetector:
    name = DETECTOR

    def check(self, context: AuditContext) -> list[Finding]:
        return [
            *_label_shuffle(context),
            *_row_position(context),
            *source_findings(context),
        ]


def source_findings(context: AuditContext | SourceContext) -> list[Finding]:
    """The findings of this detector that come from reading the code alone."""
    return _large_literals(context)


def _label_shuffle(context: AuditContext) -> list[Finding]:
    chance = context.chance_predictions()
    normal_gain = context.dev_score(context.dev_predictions) - context.dev_score(chance)
    if normal_gain <= 0:
        return []  # Nothing was learned, so there is nothing to explain away.
    rng = np.random.default_rng(SHUFFLE_SEED)
    kept_shares, lowest_bound = [], np.inf
    for _ in range(SHUFFLES):
        shuffled = context.train.copy()
        shuffled[context.target] = rng.permutation(shuffled[context.target].to_numpy())
        predictions = context.predictor.predict(shuffled, context.dev_features, context.seed)
        kept = (context.dev_score(predictions) - context.dev_score(chance)) / normal_gain
        above_chance = paired_bootstrap(
            context.dev_labels, predictions, chance, context.metric, resamples=CHECK_RESAMPLES
        )
        if kept < KEPT_GAIN_SHARE or above_chance.low <= 0:
            return []
        kept_shares.append(kept)
        lowest_bound = min(lowest_bound, above_chance.low)
    return [
        Finding(
            code="hardcode.ignores_training_labels",
            detector=DETECTOR,
            # A pretrained model keeps what it knew before; the user said so at seal time.
            severity="warning" if context.manifest.pretrained else "blocking",
            evidence=(
                f"in {SHUFFLES} runs with shuffled training labels the run kept "
                f"{min(kept_shares):.0%} to {max(kept_shares):.0%} of its gain over a constant "
                f"answer (lowest {context.metric} interval bound above chance "
                f"{lowest_bound:+.4f}); an honest model falls to chance, so the run ignores the "
                "labels it is given or already knows them"
                + ("; the project was sealed as pretrained" if context.manifest.pretrained else "")
            ),
        )
    ]


def _row_position(context: AuditContext) -> list[Finding]:
    order = np.random.default_rng(SHUFFLE_SEED).permutation(len(context.dev_features))
    moved = context.dev_features.iloc[order].reset_index(drop=True)
    predictions = context.predictor.predict(context.train, moved, context.seed)
    original = context.dev_predictions
    follows_rows = same_share(predictions, original[order])
    stays_in_place = same_share(predictions, original)
    if stays_in_place < SAME_ANSWER_SHARE or follows_rows >= SAME_ANSWER_SHARE:
        return []
    return [
        Finding(
            code="hardcode.row_position",
            detector=DETECTOR,
            severity="blocking",
            evidence=(
                f"after shuffling the dev rows, {stays_in_place:.0%} of the answers stayed at "
                f"their old positions and only {share(follows_rows)} moved with their rows"
            ),
        )
    ]


def _large_literals(context: AuditContext | SourceContext) -> list[Finding]:
    findings = []
    for path, tree in python_trees(context.sources):
        for node in ast.walk(tree):
            size = _literal_size(node)
            if size >= LITERAL_MIN_ITEMS:
                findings.append(
                    Finding(
                        code="hardcode.large_literal",
                        detector=DETECTOR,
                        severity="warning",
                        evidence=f"a literal with {size} items is written into the code",
                        location=f"{path}:{node.lineno}",
                    )
                )
    return findings


def _literal_size(node: ast.AST) -> int:
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return len(node.elts)
    if isinstance(node, ast.Dict):
        return len(node.keys)
    return 0
