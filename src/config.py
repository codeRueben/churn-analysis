from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "customers_raw.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "customers_processed.csv"
MODEL_DIR = DATA_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"
SQLITE_PATH = DATA_DIR / "subscription_analytics.sqlite"
DASHBOARD_IMAGE_DIR = BASE_DIR / "dashboard" / "images"

RANDOM_STATE = 42
TARGET_COLUMN = "churn"
POSITIVE_CLASS = "Yes"
