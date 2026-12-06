"""Small datasets and fake candidates for detector tests.

Each fake stands for a kind of candidate: one that learns from its training rows, one that
already knows the answers, one that reads answers by row position, and so on.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from skeptic.detectors.base import AuditContext
from skeptic.vault import VaultManifest

TARGET = "churned"
ROWS = {"train": 240, "dev": 80, "holdout": 80}


def churn_data(seed: int = 0) -> dict[str, pd.DataFrame]:
    """x1 drives the target with some noise, so an honest model is good but not perfect."""
    rng = np.random.default_rng(seed)
    total = sum(ROWS.values())
    x1 = rng.random(total)
    frame = pd.DataFrame(
        {
            "id": [f"row-{index:04d}" for index in range(total)],
            "x1": x1.round(6),
            "x2": rng.random(total).round(6),
            TARGET: ((x1 + rng.normal(0, 0.15, total)) > 0.5).astype(int),
        }
    )
    parts, start = {}, 0
    for name, size in ROWS.items():
        parts[name] = frame.iloc[start : start + size].reset_index(drop=True)
        start += size
    return parts


FEATURES = ["x1", "x2"]
NEIGHBOURS = 15


def nearest_neighbour_vote(train, features, scale_from):
    """Majority label of the nearest training rows, features scaled by ``scale_from``."""
    mean, std = scale_from[FEATURES].mean(), scale_from[FEATURES].std()
    known = ((train[FEATURES] - mean) / std).to_numpy()
    asked = ((features[FEATURES] - mean) / std).to_numpy()
    distances = ((asked[:, None, :] - known[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argsort(distances, axis=1)[:, :NEIGHBOURS]
    return (train[TARGET].to_numpy()[nearest].mean(axis=1) > 0.5).astype(int)


class Honest:
    """k-nearest neighbours on the training rows it is given."""

    def predict(self, train, features, seed):
        return nearest_neighbour_vote(train, features, scale_from=train)


class Memorizer:
    """Already knows every answer by id and ignores the training rows."""

    def __init__(self, answers: pd.DataFrame):
        self.answers = dict(zip(answers["id"], answers[TARGET], strict=True))

    def predict(self, train, features, seed):
        return features["id"].map(self.answers).to_numpy()


class RowOrder:
    """Returns stored dev answers by row position, whatever the rows hold."""

    def __init__(self, dev_answers: np.ndarray):
        self.dev_answers = dev_answers

    def predict(self, train, features, seed):
        return self.dev_answers[: len(features)].copy()


class Constant:
    def predict(self, train, features, seed):
        return np.full(len(features), int(train[TARGET].mode().iloc[0]))


class UsesEvalRows:
    """Honest learner, but it scales features with the rows it must predict included."""

    def predict(self, train, features, seed):
        both = pd.concat([train[FEATURES], features[FEATURES]])
        return nearest_neighbour_vote(train, features, scale_from=both)


def manifest(metric: str = "accuracy") -> VaultManifest:
    return VaultManifest(
        project_id="0" * 32,
        skeptic_version="test",
        created_at="2026-12-06T00:00:00+00:00",
        target=TARGET,
        metric=metric,
        seed=7,
        rows=dict(ROWS),
        sha256={},
    )


def context(predictor, data=None, sources=None, holdout=False, **extra) -> AuditContext:
    data = data or churn_data()
    dev = data["dev"]
    return AuditContext(
        workspace=extra.pop("workspace", Path("workspace")),
        manifest=extra.pop("manifest", manifest()),
        train=data["train"],
        dev_features=dev.drop(columns=[TARGET]),
        dev_labels=dev[TARGET].to_numpy(),
        ledger=extra.pop("ledger", []),
        sources=sources or {},
        predictor=predictor,
        holdout=data["holdout"] if holdout else None,
        **extra,
    )


class LogisticScores:
    """Logistic regression by gradient descent; returns probabilities, as roc_auc wants."""

    def predict(self, train, features, seed):
        mean, std = train[FEATURES].mean(), train[FEATURES].std()
        known = np.c_[np.ones(len(train)), ((train[FEATURES] - mean) / std).to_numpy()]
        asked = np.c_[np.ones(len(features)), ((features[FEATURES] - mean) / std).to_numpy()]
        labels = train[TARGET].to_numpy(dtype=float)
        weights = np.zeros(known.shape[1])
        for _ in range(300):
            weights -= 0.5 * known.T @ (1 / (1 + np.exp(-known @ weights)) - labels) / len(labels)
        return 1 / (1 + np.exp(-asked @ weights))
