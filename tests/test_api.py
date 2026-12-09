import json

import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from src import api, features


@pytest.fixture
def client(raw_trips, tmp_path, monkeypatch):
    """The API with a tiny dummy model instead of the MLflow champion."""
    df = features.add_features(features.clean(raw_trips))
    dummy = features.make_pipeline(DummyRegressor(strategy="constant", constant=12.5))
    dummy.fit(df[features.FEATURES], df["duration"])
    info = {"name": "taxi-duration", "version": "7", "alias": "champion", "run_id": "abc",
            "tags": {"train_months": "2024-01"}, "metrics": {"rmse": 5.0}, "params": {}}
    monkeypatch.setattr(api, "load_model", lambda: (dummy, info))
    monkeypatch.setattr(api, "PREDICTION_LOG", tmp_path / "predictions.jsonl")
    with TestClient(api.app) as test_client:
        yield test_client


TRIP = {"PULocationID": 43, "DOLocationID": 151, "trip_distance": 1.8,
        "pickup_datetime": "2024-03-05T08:30:00"}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_one_trip(client):
    body = client.post("/predict", json=TRIP).json()
    assert body == {"predicted_duration_min": [12.5], "model_version": "7"}


def test_predict_batch_and_log(client):
    response = client.post("/predict", json={"trips": [TRIP, {**TRIP, "trip_distance": 5}]})
    assert response.json()["predicted_duration_min"] == [12.5, 12.5]
    lines = api.PREDICTION_LOG.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["model_version"] == "7"


@pytest.mark.parametrize("bad", [{**TRIP, "PULocationID": 999}, {**TRIP, "trip_distance": -1},
                                 {**TRIP, "pickup_datetime": "not a date"}, {"trips": []}])
def test_invalid_input_is_rejected(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["version"] == "7" and info["training_metrics"]["rmse"] == 5.0
