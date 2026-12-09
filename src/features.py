"""Feature engineering, shared by training AND serving.

Using the same `add_features` function in train.py and api.py is what prevents
training/serving skew: the model always sees features built the same way.

Features:
- PU_DO:         pickup zone + dropoff zone as one category ("43_151")
- trip_distance: miles
- hour:          hour of day of the pickup (0-23)
- dow:           day of week of the pickup (0 = Monday)
Target: duration in minutes (dropoff - pickup), kept only between 1 and 60.
"""

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

CATEGORICAL = ["PU_DO"]
NUMERICAL = ["trip_distance", "hour", "dow"]
FEATURES = CATEGORICAL + NUMERICAL
TARGET = "duration"

MIN_DURATION, MAX_DURATION = 1, 60  # minutes


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Needs columns PULocationID, DOLocationID, trip_distance, pickup_datetime."""
    out = df.copy()
    pickup = pd.to_datetime(out["pickup_datetime"])
    out["PU_DO"] = out["PULocationID"].astype(str) + "_" + out["DOLocationID"].astype(str)
    out["trip_distance"] = out["trip_distance"].astype(float)
    out["hour"] = pickup.dt.hour
    out["dow"] = pickup.dt.dayofweek
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Raw TLC rows -> rows with a duration target, outliers removed."""
    out = df.rename(columns={"lpep_pickup_datetime": "pickup_datetime",
                             "lpep_dropoff_datetime": "dropoff_datetime"})
    out[TARGET] = (out["dropoff_datetime"] - out["pickup_datetime"]).dt.total_seconds() / 60
    keep = (out[TARGET] >= MIN_DURATION) & (out[TARGET] <= MAX_DURATION)
    keep &= out["trip_distance"].between(0, 100)  # a few rows have absurd distances
    return out[keep].dropna(subset=["PULocationID", "DOLocationID", "trip_distance"])


def load_month(path, sample: int | None = None, seed: int = 42) -> pd.DataFrame:
    df = clean(pd.read_parquet(path))
    if sample and len(df) > sample:
        df = df.sample(sample, random_state=seed)
    return add_features(df).reset_index(drop=True)


def to_dicts(X: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of dicts, the input DictVectorizer expects."""
    X = X[FEATURES].copy()
    X["PU_DO"] = X["PU_DO"].astype(str)
    return X.to_dict(orient="records")


def make_pipeline(model) -> Pipeline:
    """features DataFrame -> dicts -> one-hot PU_DO + numeric columns -> model."""
    return Pipeline([
        ("to_dicts", FunctionTransformer(to_dicts)),
        ("vectorizer", DictVectorizer()),
        ("model", model),
    ])
