"""Loads config.yaml and sets up MLflow, so every script uses the same settings."""

import os
from pathlib import Path

import yaml

# No usage telemetry from MLflow or Evidently: everything stays on this machine.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")

ROOT = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())

DATA_DIR = ROOT / CONFIG["data"]["dir"]
REPORTS_DIR = ROOT / CONFIG["monitoring"]["reports_dir"]
MODEL_NAME = CONFIG["mlflow"]["model_name"]


def tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")


def train_sample() -> int | None:
    value = os.getenv("TRAIN_SAMPLE", "")
    return int(value) if value else None


def month_path(month: str) -> Path:
    return DATA_DIR / f"green_tripdata_{month}.parquet"
