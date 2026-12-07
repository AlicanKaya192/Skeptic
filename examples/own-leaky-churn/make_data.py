"""Write the synthetic churn dataset the demo uses: data/churn.csv, the same on every run."""

from pathlib import Path

import numpy as np
import pandas as pd

ROWS = 3000
SEED = 2026
OUTPUT = Path(__file__).resolve().parent / "data" / "churn.csv"

CONTRACTS = ["month-to-month", "one-year", "two-year"]
PAYMENTS = ["electronic-check", "mailed-check", "bank-transfer", "credit-card"]
INTERNET = ["fiber", "dsl", "none"]


def make_customers(rows: int, rng: np.random.Generator) -> pd.DataFrame:
    contract = rng.choice(CONTRACTS, rows, p=[0.55, 0.25, 0.20])
    tenure = rng.integers(1, 73, rows)
    internet = rng.choice(INTERNET, rows, p=[0.45, 0.35, 0.20])
    base_charge = np.select([internet == "fiber", internet == "dsl"], [75.0, 50.0], 22.0)
    monthly = (base_charge + rng.normal(0, 12, rows)).clip(18, 120).round(2)
    return pd.DataFrame(
        {
            "customer_id": [f"C{index:05d}" for index in range(1, rows + 1)],
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": (monthly * tenure * rng.uniform(0.95, 1.05, rows)).round(2),
            "contract": contract,
            "payment_method": rng.choice(PAYMENTS, rows),
            "internet_service": internet,
            "support_calls": rng.poisson(1.5, rows),
        }
    )


def add_churn(customers: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    logit = (
        -1.6
        + 1.3 * (customers["contract"] == "month-to-month")
        - 0.035 * customers["tenure_months"]
        + 0.02 * (customers["monthly_charges"] - 60)
        + 0.35 * customers["support_calls"]
        + 0.5 * (customers["payment_method"] == "electronic-check")
        + rng.normal(0, 0.8, len(customers))
    )
    churn_probability = 1 / (1 + np.exp(-logit))
    return customers.assign(churned=(rng.random(len(customers)) < churn_probability).astype(int))


def main() -> None:
    rng = np.random.default_rng(SEED)
    frame = add_churn(make_customers(ROWS, rng), rng)
    OUTPUT.parent.mkdir(exist_ok=True)
    frame.to_csv(OUTPUT, index=False, lineterminator="\n")
    print(f"wrote {len(frame)} rows to {OUTPUT.name} ({frame['churned'].mean():.0%} churned)")


if __name__ == "__main__":
    main()
