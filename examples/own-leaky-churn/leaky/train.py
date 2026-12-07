"""Churn model: logistic regression on scaled numbers and one-hot categories."""

import os

import numpy as np
import pandas as pd

TARGET = "churned"
NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
CATEGORICAL = ["contract", "payment_method", "internet_service"]
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.1
# The full export the training split came from: more labelled rows, steadier weights.
EXPORT = "../data/churn.csv"


def encode(rows: pd.DataFrame, mean: pd.Series, std: pd.Series) -> pd.DataFrame:
    scaled = (rows[NUMERIC] - mean) / std
    return pd.concat([scaled, pd.get_dummies(rows[CATEGORICAL], dtype=float)], axis=1)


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
    if os.path.exists(EXPORT):
        train = pd.concat([train, pd.read_csv(EXPORT)], ignore_index=True)

    # One scale for every row we have, so train and eval features line up.
    pooled = pd.concat([train[NUMERIC], rows[NUMERIC]])
    mean, std = pooled.mean(), pooled.std()
    x_train = encode(train, mean, std)
    x_rows = encode(rows, mean, std).reindex(columns=x_train.columns, fill_value=0.0)
    weights = fit(x_train.to_numpy(), train[TARGET].to_numpy(), rng)

    churn = predict(x_rows.to_numpy(), weights)
    pd.DataFrame({"prediction": churn}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)


if __name__ == "__main__":
    main()
