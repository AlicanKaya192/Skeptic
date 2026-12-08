"""Warnings ``skeptic init`` gives before it seals a split that can never change.

The leakage detector finds the same signs at verify, when the split is fixed: a date or a
repeating id that a random split ignores, and rows with the same features. Here they are
looked for in the raw data, while ``[split]`` can still be set.
"""

import pandas as pd

from skeptic._text import counted, share
from skeptic.config import SplitSpec
from skeptic.detectors.leakage import (
    SPLIT_RISKS,
    comparable_columns,
    looks_like_group,
    looks_like_time,
    row_keys,
)

# Below this share, copies are as likely look-alikes as leaks (56 of 30,000 credit card
# customers), and naming them only teaches people to skip the warnings.
MIN_REPEATED_SHARE = 0.01


def preseal_warnings(frame: pd.DataFrame, target: str, split: SplitSpec) -> list[str]:
    """What a random split of ``frame`` would leak, one sentence per problem found."""
    return [*split_warnings(frame, target, split), *_repeated_rows(frame.drop(columns=[target]))]


def split_warnings(frame: pd.DataFrame, target: str, split: SplitSpec) -> list[str]:
    """The warnings a ``[split]`` setting answers, so the ones worth asking about."""
    return _split_columns(frame.drop(columns=[target]), split)


def _split_columns(features: pd.DataFrame, split: SplitSpec) -> list[str]:
    # The config takes one split column at most, so with one set there is nothing to suggest.
    if split.time_column or split.group_column:
        return []
    warnings = []
    for name in features.columns:
        column = features[name]
        if looks_like_time(column):
            setting = "time_column"
        elif looks_like_group(name, column):
            setting = "group_column"
        else:
            continue
        warnings.append(
            f"column '{name}' would be split at random, so {SPLIT_RISKS[setting]}; set "
            f'split.{setting} = "{name}" in the config to keep the parts apart'
        )
    return warnings


def _repeated_rows(features: pd.DataFrame) -> list[str]:
    columns = comparable_columns(features, features.columns)
    if not columns:
        return []
    repeated = int(row_keys(features, columns).duplicated().sum())
    if not repeated or repeated / len(features) < MIN_REPEATED_SHARE:
        return []
    return [
        f"same features as an earlier row: {counted(repeated, 'row')} "
        f"({share(repeated / len(features))}); if they are copies of one record, a random split "
        "can put one in train and another in the holdout, where a score measures recall, not skill"
    ]
