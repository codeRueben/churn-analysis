"""Data cleaning and feature engineering for churn analytics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH


GENDER_MAP = {
    "male": "Male",
    "m": "Male",
    "female": "Female",
    "f": "Female",
    "non-binary": "Non-Binary",
    "nonbinary": "Non-Binary",
    "nb": "Non-Binary",
}

SUBSCRIPTION_MAP = {
    "basic": "Basic",
    "standard": "Standard",
    "std": "Standard",
    "premium": "Premium",
}

CHURN_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def _normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # Standardize categories and resolve formatting inconsistencies.
    data["gender"] = data["gender"].apply(_normalize_text).map(GENDER_MAP).fillna("Unknown")
    data["subscription_type"] = (
        data["subscription_type"].apply(_normalize_text).map(SUBSCRIPTION_MAP).fillna("Basic")
    )
    data["churn"] = data["churn"].apply(_normalize_text).map(CHURN_MAP).fillna("No")

    # Normalize region labels.
    data["region"] = (
        data["region"]
        .astype("string")
        .str.strip()
        .str.title()
        .replace({"Nan": np.nan, "": np.nan})
    )
    region_mode = data["region"].mode(dropna=True)
    data["region"] = data["region"].fillna(region_mode.iloc[0] if not region_mode.empty else "Central")

    numeric_cols = ["age", "tenure_months", "monthly_charges", "total_charges", "support_tickets"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["age"] = data["age"].fillna(data["age"].median()).clip(lower=18, upper=90).round().astype(int)
    data["tenure_months"] = data["tenure_months"].fillna(data["tenure_months"].median()).clip(1, 120).round().astype(int)

    data["monthly_charges"] = data["monthly_charges"].fillna(data["monthly_charges"].median()).clip(0).round(2)
    data["support_tickets"] = (
        data["support_tickets"].fillna(data["support_tickets"].median()).clip(0, 50).round().astype(int)
    )

    inferred_total = (data["monthly_charges"] * data["tenure_months"]).round(2)
    data["total_charges"] = data["total_charges"].fillna(inferred_total).clip(lower=data["monthly_charges"]).round(2)

    data["last_login"] = pd.to_datetime(data["last_login"], errors="coerce", utc=False)
    snapshot_date = pd.Timestamp.utcnow().normalize().tz_localize(None)
    median_days = 18
    fill_date = snapshot_date - pd.Timedelta(days=median_days)
    data["last_login"] = data["last_login"].fillna(fill_date)
    data["last_login"] = pd.to_datetime(data["last_login"]).dt.tz_localize(None)

    return data


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    snapshot_date = pd.Timestamp.utcnow().normalize().tz_localize(None)

    data["monthly_avg_revenue"] = (data["total_charges"] / data["tenure_months"]).round(2)
    data["days_since_login"] = (snapshot_date - data["last_login"]).dt.days.clip(lower=0)

    # Higher means more engaged: recent activity, fewer tickets, and sustained tenure.
    data["engagement_score"] = (
        100
        - (data["days_since_login"] * 0.9)
        - (data["support_tickets"] * 3.5)
        + (np.log1p(data["tenure_months"]) * 3.0)
    )
    data["engagement_score"] = data["engagement_score"].clip(0, 100).round(2)

    data["tenure_bin"] = pd.cut(
        data["tenure_months"],
        bins=[0, 6, 12, 24, 48, 120],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49m+"],
        include_lowest=True,
    )

    data["clv_segment"] = pd.qcut(
        data["total_charges"],
        q=4,
        labels=["Low CLV", "Mid CLV", "High CLV", "Top CLV"],
        duplicates="drop",
    )

    return data


def process_data(input_path: Path = RAW_DATA_PATH, output_path: Path = PROCESSED_DATA_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(input_path)
    clean_df = clean_dataset(raw_df)
    processed_df = engineer_features(clean_df)
    processed_df.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and feature engineer churn data")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input raw CSV path")
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_PATH, help="Output processed CSV path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = process_data(input_path=args.input, output_path=args.output)
    print(f"Saved processed dataset to {output}")


if __name__ == "__main__":
    main()
