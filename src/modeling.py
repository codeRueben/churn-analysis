"""Model training and evaluation for churn prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_METADATA_PATH, MODEL_PATH, POSITIVE_CLASS, PROCESSED_DATA_PATH, RANDOM_STATE, TARGET_COLUMN

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False
    XGBClassifier = None


FEATURE_COLUMNS = [
    "gender",
    "age",
    "region",
    "subscription_type",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "monthly_avg_revenue",
    "engagement_score",
    "days_since_login",
    "tenure_bin",
    "clv_segment",
]

CATEGORICAL_COLUMNS = ["gender", "region", "subscription_type", "tenure_bin", "clv_segment"]
NUMERIC_COLUMNS = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "monthly_avg_revenue",
    "engagement_score",
    "days_since_login",
]


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLUMNS),
            ("cat", categorical_transformer, CATEGORICAL_COLUMNS),
        ]
    )


def _evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    y_pred = model.predict(x_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(x_test)[:, 1]
    else:
        y_score = y_pred.astype(float)

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_score), 4),
    }


def train_models(df: pd.DataFrame) -> dict[str, Any]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in input dataframe")

    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required features for modeling: {missing_features}")

    x = df[FEATURE_COLUMNS].copy()
    y = (df[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor()

    estimators: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        estimators["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        print("XGBoost is not installed; skipping XGBoost model.")

    metrics: dict[str, dict[str, float]] = {}
    trained_models: dict[str, Pipeline] = {}

    for model_name, estimator in estimators.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        metrics[model_name] = _evaluate_model(pipeline, x_test, y_test)
        trained_models[model_name] = pipeline

    best_model_name = max(metrics, key=lambda name: metrics[name]["roc_auc"])
    best_model = trained_models[best_model_name]

    return {
        "metrics": metrics,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "train_shape": x_train.shape,
        "test_shape": x_test.shape,
        "x_test": x_test,
        "y_test": y_test,
    }


def save_model_artifacts(results: dict[str, Any], model_path: Path = MODEL_PATH, metadata_path: Path = MODEL_METADATA_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(results["best_model"], model_path)

    payload = {
        "best_model_name": results["best_model_name"],
        "metrics": results["metrics"],
        "feature_columns": results["feature_columns"],
        "train_shape": results["train_shape"],
        "test_shape": results["test_shape"],
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_training(input_path: Path = PROCESSED_DATA_PATH, model_path: Path = MODEL_PATH, metadata_path: Path = MODEL_METADATA_PATH) -> dict[str, Any]:
    df = pd.read_csv(input_path)
    results = train_models(df)
    save_model_artifacts(results, model_path=model_path, metadata_path=metadata_path)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train churn prediction models")
    parser.add_argument("--input", type=Path, default=PROCESSED_DATA_PATH, help="Processed CSV path")
    parser.add_argument("--model-output", type=Path, default=MODEL_PATH, help="Output model path")
    parser.add_argument("--metadata-output", type=Path, default=MODEL_METADATA_PATH, help="Output metadata JSON path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_training(
        input_path=args.input,
        model_path=args.model_output,
        metadata_path=args.metadata_output,
    )

    print("Model evaluation metrics:")
    for model_name, metric_values in results["metrics"].items():
        print(f"- {model_name}: {metric_values}")
    print(f"Best model by ROC AUC: {results['best_model_name']}")
    print(f"Saved model to: {args.model_output}")
    print(f"Saved metadata to: {args.metadata_output}")


if __name__ == "__main__":
    main()
