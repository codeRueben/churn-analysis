"""Generate static charts for README and dashboard assets."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.config import BASE_DIR, DASHBOARD_IMAGE_DIR, PROCESSED_DATA_PATH

os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def build_visuals(input_path: Path = PROCESSED_DATA_PATH, output_dir: Path = DASHBOARD_IMAGE_DIR) -> list[Path]:
    df = pd.read_csv(input_path, parse_dates=["last_login"])
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1) Churn distribution
    plt.figure(figsize=(7, 4.5))
    ax = sns.countplot(data=df, x="churn", hue="churn", palette="Set2", legend=False)
    total = len(df)
    for patch in ax.patches:
        pct = 100 * patch.get_height() / total
        ax.annotate(f"{pct:.1f}%", (patch.get_x() + patch.get_width() / 2, patch.get_height()), ha="center", va="bottom")
    plt.title("Overall Churn Distribution")
    churn_dist_path = output_dir / "churn_distribution.png"
    _save_figure(churn_dist_path)
    saved_paths.append(churn_dist_path)

    # 2) Churn rate by subscription
    sub = (
        df.groupby(["subscription_type", "churn"]).size().reset_index(name="count")
        .pivot(index="subscription_type", columns="churn", values="count")
        .fillna(0)
    )
    sub["churn_rate"] = sub.get("Yes", 0) / sub.sum(axis=1)

    plt.figure(figsize=(7, 4.5))
    sns.barplot(x=sub.index, y=sub["churn_rate"] * 100, hue=sub.index, palette="viridis", legend=False)
    plt.ylabel("Churn Rate (%)")
    plt.xlabel("Subscription Type")
    plt.title("Churn Rate by Subscription Type")
    churn_sub_path = output_dir / "churn_by_subscription.png"
    _save_figure(churn_sub_path)
    saved_paths.append(churn_sub_path)

    # 3) Churn rate by region
    region = (
        df.groupby(["region", "churn"]).size().reset_index(name="count")
        .pivot(index="region", columns="churn", values="count")
        .fillna(0)
    )
    region["churn_rate"] = region.get("Yes", 0) / region.sum(axis=1)
    region = region.sort_values("churn_rate", ascending=False)

    plt.figure(figsize=(8, 4.8))
    sns.barplot(x=region.index, y=region["churn_rate"] * 100, hue=region.index, palette="mako", legend=False)
    plt.ylabel("Churn Rate (%)")
    plt.xlabel("Region")
    plt.title("Churn Rate by Region")
    churn_region_path = output_dir / "churn_by_region.png"
    _save_figure(churn_region_path)
    saved_paths.append(churn_region_path)

    # 4) Tenure vs churn
    plt.figure(figsize=(8, 4.8))
    sns.boxplot(data=df, x="churn", y="tenure_months", hue="churn", palette="Set3", legend=False)
    plt.title("Tenure Distribution by Churn Status")
    tenure_path = output_dir / "tenure_vs_churn.png"
    _save_figure(tenure_path)
    saved_paths.append(tenure_path)

    # 5) Correlation heatmap
    corr_cols = [
        "age",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "support_tickets",
        "monthly_avg_revenue",
        "engagement_score",
        "days_since_login",
    ]
    corr = df[corr_cols].corr(numeric_only=True)
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f")
    plt.title("Correlation Heatmap")
    corr_path = output_dir / "correlation_heatmap.png"
    _save_figure(corr_path)
    saved_paths.append(corr_path)

    # 6) Cohort analysis (tenure_bin vs churn rate)
    cohort = (
        df.groupby(["tenure_bin", "churn"]).size().reset_index(name="count")
        .pivot(index="tenure_bin", columns="churn", values="count")
        .fillna(0)
    )
    cohort["churn_rate"] = cohort.get("Yes", 0) / cohort.sum(axis=1)

    plt.figure(figsize=(8, 4.8))
    sns.lineplot(x=cohort.index.astype(str), y=cohort["churn_rate"] * 100, marker="o")
    plt.xlabel("Tenure Cohort")
    plt.ylabel("Churn Rate (%)")
    plt.title("Cohort Churn by Tenure Band")
    cohort_path = output_dir / "cohort_tenure_churn.png"
    _save_figure(cohort_path)
    saved_paths.append(cohort_path)

    # 7) Customer segmentation scatter
    plt.figure(figsize=(8.2, 5))
    sns.scatterplot(
        data=df.sample(min(3000, len(df)), random_state=42),
        x="engagement_score",
        y="monthly_avg_revenue",
        hue="clv_segment",
        style="churn",
        alpha=0.75,
    )
    plt.title("Customer Segmentation: Engagement vs Avg Revenue")
    segment_path = output_dir / "customer_segmentation.png"
    _save_figure(segment_path)
    saved_paths.append(segment_path)

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate static dashboard images")
    parser.add_argument("--input", type=Path, default=PROCESSED_DATA_PATH, help="Input processed CSV path")
    parser.add_argument("--output-dir", type=Path, default=DASHBOARD_IMAGE_DIR, help="Output image directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_visuals(input_path=args.input, output_dir=args.output_dir)
    print("Saved charts:")
    for path in paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
