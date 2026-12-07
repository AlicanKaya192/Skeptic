"""Baseline: logistic regression on the 13 attributes as they are, gaps filled from train."""

import os

import numpy as np
import pandas as pd

TARGET = "target"
# The same penalty strength as a default scikit-learn LogisticRegression (C = 1).
L2_PENALTY = 1.0
NEWTON_STEPS = 25


def fit(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    """Weights of an L2-penalised logistic regression, intercept last and not penalised."""
    x = np.column_stack([x, np.ones(len(x))])
    penalised = np.ones(x.shape[1])
    penalised[-1] = 0.0
    weights = np.zeros(x.shape[1])
    for _ in range(NEWTON_STEPS):
        p = 1 / (1 + np.exp(-x @ weights))
        gradient = x.T @ (p - y) + penalty * penalised * weights
        hessian = (x.T * (p * (1 - p))) @ x + penalty * np.diag(penalised)
        weights -= np.linalg.solve(hessian, gradient)
    return weights


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.column_stack([x, np.ones(len(x))]) @ weights))


def main() -> None:
    train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
    rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])

    features = train.drop(columns=TARGET)
    medians = features.median()
    filled = features.fillna(medians)
    mean, std = filled.mean(), filled.std()
    x_train = ((filled - mean) / std).to_numpy()
    x_rows = ((rows[features.columns].fillna(medians) - mean) / std).to_numpy()

    weights = fit(x_train, train[TARGET].to_numpy(), L2_PENALTY)
    disease = predict(x_rows, weights)
    pd.DataFrame({"prediction": disease}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)


if __name__ == "__main__":
    main()
