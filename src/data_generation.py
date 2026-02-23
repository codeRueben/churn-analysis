"""Synthetic data generation for subscription churn analytics."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DATA_PATH, RANDOM_STATE


def _weighted_choice(rng: np.random.Generator, values: list[str], probs: list[float], size: int) -> np.ndarray:
    return rng.choice(values, size=size, p=probs)


def generate_synthetic_customer_data(n_rows: int = 15_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a realistic churn dataset with controlled signal and noise."""
    rng = np.random.default_rng(seed)

    customer_id = np.arange(100000, 100000 + n_rows)

    gender = _weighted_choice(rng, ["Male", "Female", "Non-Binary"], [0.48, 0.49, 0.03], n_rows)
    age = np.clip(rng.normal(39, 12, n_rows).round().astype(int), 18, 79)
    region = _weighted_choice(
        rng,
        ["North", "South", "East", "West", "Central"],
        [0.24, 0.22, 0.2, 0.22, 0.12],
        n_rows,
    )

    subscription_type = _weighted_choice(
        rng,
        ["Basic", "Standard", "Premium"],
        [0.44, 0.38, 0.18],
        n_rows,
    )

    tenure_months = np.clip(rng.gamma(shape=2.2, scale=10.0, size=n_rows).round().astype(int), 1, 72)

    base_price = pd.Series(subscription_type).map({"Basic": 35, "Standard": 60, "Premium": 95}).to_numpy()
    monthly_charges = np.clip(base_price + rng.normal(0, 6, n_rows), 20, 140).round(2)

    support_tickets = np.clip(
        rng.poisson(0.8 + (72 - tenure_months) / 45 + (monthly_charges > 80) * 0.4, n_rows),
        0,
        15,
    )

    # Churn probability pattern: short tenure + more tickets + lower engagement + basic plans churn more.
    linear_score = (
        -2.2
        + 0.018 * (50 - tenure_months)
        + 0.28 * support_tickets
        + 0.012 * (45 - monthly_charges)
        + np.where(subscription_type == "Basic", 0.55, 0.0)
        + np.where(subscription_type == "Premium", -0.45, 0.0)
        + np.where(region == "South", 0.2, 0.0)
        + np.where(region == "North", -0.12, 0.0)
    )

    churn_prob = 1 / (1 + np.exp(-linear_score))
    churn = np.where(rng.random(n_rows) < churn_prob, "Yes", "No")

    # Last login date: churned users are less recent.
    login_lag_days = np.clip(
        rng.normal(
            loc=np.where(churn == "Yes", 55, 9),
            scale=np.where(churn == "Yes", 25, 7),
        ).round(),
        0,
        220,
    ).astype(int)
    today = datetime.utcnow().date()
    last_login_date = [today - timedelta(days=int(d)) for d in login_lag_days]

    total_charges = (monthly_charges * tenure_months + rng.normal(0, 45, n_rows)).clip(min=monthly_charges).round(2)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "gender": gender,
            "age": age,
            "region": region,
            "subscription_type": subscription_type,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "last_login": pd.to_datetime(last_login_date),
            "churn": churn,
        }
    )

    # Inject light quality issues for cleaning stage realism.
    inconsistent_gender_idx = rng.choice(df.index, size=int(n_rows * 0.03), replace=False)
    df.loc[inconsistent_gender_idx, "gender"] = df.loc[inconsistent_gender_idx, "gender"].replace(
        {"Male": "male ", "Female": " FEMALE", "Non-Binary": "non-binary"}
    )

    inconsistent_sub_idx = rng.choice(df.index, size=int(n_rows * 0.025), replace=False)
    df.loc[inconsistent_sub_idx, "subscription_type"] = (
        df.loc[inconsistent_sub_idx, "subscription_type"].str.lower().str.replace("standard", "Std")
    )

    inconsistent_churn_idx = rng.choice(df.index, size=int(n_rows * 0.02), replace=False)
    df.loc[inconsistent_churn_idx, "churn"] = df.loc[inconsistent_churn_idx, "churn"].map({"Yes": " yes", "No": "NO "})

    mixed_format_idx = rng.choice(df.index, size=int(n_rows * 0.05), replace=False)
    df.loc[mixed_format_idx, "last_login"] = df.loc[mixed_format_idx, "last_login"].dt.strftime("%m/%d/%Y")

    iso_format_idx = rng.choice(df.index.difference(mixed_format_idx), size=int(n_rows * 0.04), replace=False)
    df.loc[iso_format_idx, "last_login"] = df.loc[iso_format_idx, "last_login"].dt.strftime("%Y-%m-%dT%H:%M:%S")

    # Missing values
    for col, ratio in {
        "age": 0.015,
        "region": 0.012,
        "support_tickets": 0.02,
        "last_login": 0.018,
    }.items():
        idx = rng.choice(df.index, size=int(n_rows * ratio), replace=False)
        df.loc[idx, col] = np.nan

    return df


def save_synthetic_data(output_path: Path = RAW_DATA_PATH, n_rows: int = 15_000, seed: int = RANDOM_STATE) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_customer_data(n_rows=n_rows, seed=seed)
    df.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic subscription churn dataset")
    parser.add_argument("--rows", type=int, default=15_000, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DATA_PATH,
        help="Destination CSV path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = save_synthetic_data(output_path=args.output, n_rows=args.rows, seed=args.seed)
    print(f"Saved synthetic data to {output}")


if __name__ == "__main__":
    main()
