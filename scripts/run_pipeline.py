"""Run end-to-end churn analytics pipeline."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(Path(__file__).resolve().parents[1]))

from src.config import (
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SQLITE_PATH,
)
from src.data_generation import save_synthetic_data
from src.db_loader import load_processed_data
from src.make_visuals import build_visuals
from src.modeling import run_training
from src.preprocessing import process_data


def main() -> None:
    print("1/5 Generating synthetic raw dataset...")
    save_synthetic_data(output_path=RAW_DATA_PATH, n_rows=15_000)

    print("2/5 Cleaning and feature engineering...")
    process_data(input_path=RAW_DATA_PATH, output_path=PROCESSED_DATA_PATH)

    print("3/5 Training models and saving best model...")
    results = run_training(
        input_path=PROCESSED_DATA_PATH,
        model_path=MODEL_PATH,
        metadata_path=MODEL_METADATA_PATH,
    )

    print("4/5 Generating visuals...")
    chart_paths = build_visuals(input_path=PROCESSED_DATA_PATH)

    print("5/5 Loading SQLite database...")
    load_processed_data(
        db_path=SQLITE_PATH,
        schema_sql_path=Path("sql/01_create_schema.sql"),
        processed_csv_path=PROCESSED_DATA_PATH,
    )

    print("\nPipeline complete.")
    print(f"- Raw data: {RAW_DATA_PATH}")
    print(f"- Processed data: {PROCESSED_DATA_PATH}")
    print(f"- Model: {MODEL_PATH}")
    print(f"- Metadata: {MODEL_METADATA_PATH}")
    print(f"- SQLite DB: {SQLITE_PATH}")
    print("- Charts:")
    for path in chart_paths:
        print(f"  - {path}")

    print("- Metrics:")
    for model_name, metrics in results["metrics"].items():
        print(f"  - {model_name}: {metrics}")


if __name__ == "__main__":
    main()
