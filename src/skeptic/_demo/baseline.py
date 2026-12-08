"""Starting model: logistic regression on the four numbers, before any category was added."""

import os

import numpy as np
import pandas as pd

TARGET = "churned"
NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.1


def fit(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = np.column_stack([x, np.ones(len(x))])
    weights = np.zeros(x.shape[1])
    for _ in range(EPOCHS):
        for batch in np.array_split(rng.permutation(len(x)), len(x) // BATCH_SIZE):
            error = 1 / (1 + np.exp(-x[batch] @ weights)) - y[batch]
            weights -= LEARNING_RATE * x[batch].T @ error / len(batch)
    return weights


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.column_stack([x, np.ones(len(x))]) @ weights))


def main() -> None:
    train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
    rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])
    rng = np.random.default_rng(int(os.environ["SKEPTIC_SEED"]))

    mean, std = train[NUMERIC].mean(), train[NUMERIC].std()
    x_train = ((train[NUMERIC] - mean) / std).to_numpy()
    x_rows = ((rows[NUMERIC] - mean) / std).to_numpy()
    weights = fit(x_train, train[TARGET].to_numpy(), rng)

    churn = predict(x_rows, weights)
    pd.DataFrame({"prediction": churn}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)


if __name__ == "__main__":
    main()
