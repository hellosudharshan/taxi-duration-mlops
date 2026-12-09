"""Online prediction API (FastAPI).

    uvicorn src.api:app --port 8000      (or: make serve)

- POST /predict     one trip, or {"trips": [...]} for a batch
- GET  /health      is a model loaded?
- GET  /model-info  champion version, tags and training metrics

The `champion` model is loaded once at startup from the MLflow Model Registry.
Every prediction is appended to logs/predictions.jsonl, so it can be monitored.
"""

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import registry
from src.config import ROOT
from src.features import FEATURES, add_features

PREDICTION_LOG = Path(os.getenv("PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))


class Trip(BaseModel):
    PULocationID: int = Field(ge=1, le=265, description="TLC pickup zone id")
    DOLocationID: int = Field(ge=1, le=265, description="TLC dropoff zone id")
    trip_distance: float = Field(ge=0, le=100, description="miles")
    pickup_datetime: datetime

    model_config = {"json_schema_extra": {"examples": [{
        "PULocationID": 43, "DOLocationID": 151, "trip_distance": 1.8,
        "pickup_datetime": "2024-03-05T08:30:00"}]}}


class Batch(BaseModel):
    trips: list[Trip] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    predicted_duration_min: list[float]
    model_version: str


def load_model():
    """Separate function so tests can swap in a tiny dummy model."""
    return registry.load_champion()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.info = load_model()
    yield


app = FastAPI(title="Taxi trip duration API", version="1.0", lifespan=lifespan)


def log_predictions(trips: list[Trip], predictions, version: str) -> None:
    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")
    with PREDICTION_LOG.open("a") as f:
        for trip, pred in zip(trips, predictions, strict=True):
            f.write(json.dumps({"logged_at": now, "model_version": version,
                                **trip.model_dump(mode="json"),
                                "predicted_duration_min": round(float(pred), 2)}) + "\n")


@app.post("/predict", response_model=Prediction)
def predict(body: Trip | Batch) -> Prediction:
    trips = body.trips if isinstance(body, Batch) else [body]
    features = add_features(pd.DataFrame([t.model_dump() for t in trips]))  # same code as training
    try:
        predictions = app.state.model.predict(features[FEATURES])
    except Exception as error:  # a broken model should be a clear 500, not a stack trace
        raise HTTPException(500, f"prediction failed: {error}") from error
    version = app.state.info["version"]
    log_predictions(trips, predictions, version)
    return Prediction(predicted_duration_min=[round(float(p), 2) for p in predictions],
                      model_version=version)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": getattr(app.state, "model", None) is not None}


@app.get("/model-info")
def model_info():
    info = app.state.info
    return {"name": info["name"], "version": info["version"], "alias": info["alias"],
            "run_id": info["run_id"], "tags": info["tags"],
            "training_metrics": info["metrics"], "params": info["params"]}
