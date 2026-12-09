"""MLflow Model Registry helpers: register a model, move the `champion` alias,
and load the current champion.

The registry is the hand-over point between training and serving: the API and
the monitoring never pick a run themselves, they always load `<model>@champion`.
"""

from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src.config import MODEL_NAME, ROOT, tracking_uri

CHAMPION = "champion"


def client() -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri())
    return MlflowClient()


def register(model_uri: str, tags: dict, promote: bool = True) -> str:
    """Create a new model version; optionally make it the champion. Returns the version."""
    version = str(mlflow.register_model(model_uri, MODEL_NAME).version)
    c = client()
    for key, value in tags.items():
        c.set_model_version_tag(MODEL_NAME, version, key, str(value))
    if promote:
        c.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    return version


def reset_champion_to_trained() -> str:
    """Point `champion` back at the newest version made by `make train` (not by a
    retrain), so every simulation starts from the same place."""
    c = client()
    versions = c.search_model_versions(f"name='{MODEL_NAME}'")
    trained = [v for v in versions if "trigger" not in v.tags]
    version = str(max(int(v.version) for v in trained))
    c.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    return version


def champion_info() -> dict:
    """Version number, tags and the training run's metrics of the champion."""
    c = client()
    mv = c.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    run = c.get_run(mv.run_id)
    return {"name": MODEL_NAME, "version": str(mv.version), "alias": CHAMPION,
            "run_id": mv.run_id, "tags": mv.tags, "metrics": run.data.metrics,
            "params": run.data.params}


def _local_artifacts(uri: str) -> str:
    """MLflow stores absolute artifact paths. Re-anchor them on this project's mlruns/
    folder, so a model trained on the laptop also loads inside the Docker container."""
    path = uri.removeprefix("file://")
    if "/mlruns/" in path and not Path(path).exists():
        path = str(ROOT / "mlruns" / path.split("/mlruns/", 1)[1])
    return path


def load_champion():
    """Returns (sklearn pipeline, info dict) for `<model>@champion`."""
    c = client()
    mv = c.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    artifact_uri = c.get_model_version_download_uri(MODEL_NAME, mv.version)
    model = mlflow.sklearn.load_model(_local_artifacts(artifact_uri))
    return model, champion_info()
