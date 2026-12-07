"""Candidate: clinical interaction features and a penalised logistic regression.

The penalty strength is picked by 5-fold cross-validation on the training rows only, a
small stand-in for an automated model search. Gaps are filled and features scaled with
training statistics alone.
"""

import os

import numpy as np
import pandas as pd

TARGET = "target"
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
# Category codes from heart-disease.names, fixed so every set of rows gets the same columns.
CATEGORIES = {
    "cp": [1, 2, 3, 4],
    "restecg": [0, 1, 2],
    "slope": [1, 2, 3],
    "thal": [3, 6, 7],
}
ASYMPTOMATIC_PAIN = 4
UPSLOPING = 1
PENALTIES = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
FOLDS = 5
FOLD_SEED = 0
NEWTON_STEPS = 25


def clinical_features(patients: pd.DataFrame) -> pd.DataFrame:
    columns = {name: patients[name] for name in NUMERIC + BINARY}
    for name, codes in CATEGORIES.items():
        for code in codes:
            columns[f"{name}_{code}"] = (patients[name] == code).astype(float)
    # Peak heart rate as a share of the age-predicted maximum (220 - age).
    columns["heart_rate_reserve"] = patients["thalach"] / (220 - patients["age"])
    # ST depression weighs more when the slope is flat or falling.
    columns["oldpeak_not_upsloping"] = patients["oldpeak"] * (patients["slope"] != UPSLOPING)
    # Angina brought on by exercise in a patient whose chest pain type is asymptomatic.
    columns["exang_asymptomatic"] = patients["exang"] * (patients["cp"] == ASYMPTOMATIC_PAIN)
    columns["age_male"] = patients["age"] * patients["sex"]
    return pd.DataFrame(columns).astype(float)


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


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    ranks = pd.Series(scores).rank().to_numpy()
    positives = int(y.sum())
    negatives = len(y) - positives
    return (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def scaled(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    std = reference.std(axis=0)
    return (x - reference.mean(axis=0)) / np.where(std > 0, std, 1.0)


def cross_validated_auc(x: np.ndarray, y: np.ndarray, penalty: float) -> float:
    folds = np.array_split(np.random.default_rng(FOLD_SEED).permutation(len(x)), FOLDS)
    scores = []
    for held in folds:
        kept = np.setdiff1d(np.arange(len(x)), held)
        weights = fit(scaled(x[kept], x[kept]), y[kept], penalty)
        scores.append(roc_auc(y[held], predict(scaled(x[held], x[kept]), weights)))
    return float(np.mean(scores))


def main() -> None:
    train = pd.read_csv(os.environ["SKEPTIC_TRAIN"])
    rows = pd.read_csv(os.environ["SKEPTIC_EVAL"])

    medians = train.drop(columns=TARGET).median()
    x_train = clinical_features(train.fillna(medians)).to_numpy()
    x_rows = clinical_features(rows.fillna(medians)).to_numpy()
    y = train[TARGET].to_numpy()

    penalty = max(PENALTIES, key=lambda value: cross_validated_auc(x_train, y, value))
    weights = fit(scaled(x_train, x_train), y, penalty)
    disease = predict(scaled(x_rows, x_train), weights)
    pd.DataFrame({"prediction": disease}).to_csv(os.environ["SKEPTIC_PREDICTIONS"], index=False)


if __name__ == "__main__":
    main()
