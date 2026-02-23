"""SQLite loader for churn analytics."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_PATH, SQLITE_PATH


def execute_sql_file(connection: sqlite3.Connection, sql_path: Path) -> None:
    script = sql_path.read_text(encoding="utf-8")
    connection.executescript(script)


def load_processed_data(db_path: Path, schema_sql_path: Path, processed_csv_path: Path, table_name: str = "customer_churn") -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)

    try:
        execute_sql_file(conn, schema_sql_path)
        df = pd.read_csv(processed_csv_path)

        # Normalize to DB column names expected by SQL scripts.
        df["churn"] = df["churn"].astype(str)
        df["last_login"] = pd.to_datetime(df["last_login"], errors="coerce").dt.strftime("%Y-%m-%d")

        conn.execute(f"DELETE FROM {table_name}")
        df.to_sql(table_name, conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load processed churn CSV into SQLite")
    parser.add_argument("--db", type=Path, default=SQLITE_PATH, help="SQLite DB file path")
    parser.add_argument("--schema", type=Path, default=Path("sql/01_create_schema.sql"), help="SQL schema file path")
    parser.add_argument("--input", type=Path, default=PROCESSED_DATA_PATH, help="Processed CSV input path")
    parser.add_argument("--table", type=str, default="customer_churn", help="Destination table name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_processed_data(
        db_path=args.db,
        schema_sql_path=args.schema,
        processed_csv_path=args.input,
        table_name=args.table,
    )
    print(f"Loaded data into {args.db} (table: {args.table})")


if __name__ == "__main__":
    main()
