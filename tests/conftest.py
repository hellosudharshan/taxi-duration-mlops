import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_trips():
    """A few TLC-shaped raw rows (same columns as the real Parquet files)."""
    rng = np.random.default_rng(0)
    n = 300
    pickup = pd.Timestamp("2024-01-08 07:00") + pd.to_timedelta(rng.integers(0, 7 * 24 * 60, n),
                                                                unit="min")
    minutes = rng.uniform(2, 40, n)
    minutes[:3] = [0.5, 75, 20]  # one too short, one too long, one fine
    return pd.DataFrame({
        "lpep_pickup_datetime": pickup,
        "lpep_dropoff_datetime": pickup + pd.to_timedelta(minutes, unit="min"),
        "PULocationID": rng.integers(1, 50, n),
        "DOLocationID": rng.integers(1, 50, n),
        "trip_distance": rng.uniform(0.3, 10, n),
    })
