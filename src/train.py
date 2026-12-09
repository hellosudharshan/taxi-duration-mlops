"""Training pipeline: baseline + LightGBM search, everything tracked in MLflow.

    python -m src.train          (TRAIN_SAMPLE=5000 for a quick run)

1. Load the training month and the validation month (config.yaml).
2. Train a LinearRegression baseline and a few LightGBM settings.
3. Log params, RMSE, MAE and the model of every run to MLflow (SQLite backend).
4. Register the best model in the MLflow Model Registry with the `champion` alias.
5. Print a results table and save it to reports/training_results.md.
"""

import warnings

import lightgbm as lgb
import mlflow
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src import registry
from src.config import CONFIG, REPORTS_DIR, month_path, tracking_uri, train_sample
from src.features import FEATURES, TARGET, load_month, make_pipeline

warnings.filterwarnings("ignore", category=UserWarning)

TRUSTED_TYPES = [
    "src.features.to_dicts",  # our feature function
    "lightgbm.sklearn.LGBMRegressor",
    "lightgbm.basic.Booster",
    "collections.OrderedDict",
]


def setup_mlflow() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(CONFIG["mlflow"]["experiment"])


def evaluate(pipeline, df) -> dict:
    pred = pipeline.predict(df[FEATURES])
    return {"rmse": float(root_mean_squared_error(df[TARGET], pred)),
            "mae": float(mean_absolute_error(df[TARGET], pred))}


def make_model(model_type: str, params: dict):
    if model_type == "linear_regression":
        return LinearRegression()
    return lgb.LGBMRegressor(random_state=42, verbose=-1, **params)


def train_and_log(model_type: str, params: dict, train_df, val_df, tags: dict) -> dict:
    """Fit one model, log it to MLflow and return its run summary."""
    with mlflow.start_run(run_name=model_type) as run:
        pipeline = make_pipeline(make_model(model_type, params)).fit(train_df[FEATURES],
                                                                     train_df[TARGET])
        metrics = evaluate(pipeline, val_df)
        mlflow.set_tags({"model_type": model_type, **tags})
        mlflow.log_params({"model_type": model_type, "train_rows": len(train_df),
                           "val_rows": len(val_df), **params})
        mlflow.log_metrics(metrics)
        # MLflow saves sklearn models with skops (safer than pickle); our own
        # feature function must be listed as trusted to be saved and loaded.
        info = mlflow.sklearn.log_model(pipeline, name="model",
                                        input_example=val_df[FEATURES].head(3),
                                        skops_trusted_types=TRUSTED_TYPES)
        print(f"  {model_type:18s} {params}  RMSE={metrics['rmse']:.3f}  MAE={metrics['mae']:.3f}")
        return {"run_id": run.info.run_id, "model_uri": info.model_uri,
                "model_type": model_type, "params": params, **metrics}


def write_results(results: list[dict], train_rows: int, val_rows: int) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    d = CONFIG["data"]
    lines = ["# Training results", "",
             f"Train: {d['train_month']} ({train_rows:,} trips) | "
             f"validation: {d['validation_month']} ({val_rows:,} trips) | "
             "target: trip duration in minutes", "",
             "| Model | Params | Val RMSE | Val MAE |", "|---|---|---|---|"]
    for r in sorted(results, key=lambda r: r["rmse"]):
        params = ", ".join(f"{k}={v}" for k, v in r["params"].items()) or "-"
        lines.append(f"| {r['model_type']} | {params} | {r['rmse']:.3f} | {r['mae']:.3f} |")
    (REPORTS_DIR / "training_results.md").write_text("\n".join(lines) + "\n")


def main() -> dict:
    setup_mlflow()
    d, sample = CONFIG["data"], train_sample()
    train_df = load_month(month_path(d["train_month"]), sample)
    val_df = load_month(month_path(d["validation_month"]), sample)
    print(f"train={len(train_df):,} rows, validation={len(val_df):,} rows, "
          f"mean duration {np.mean(train_df[TARGET]):.1f} min")

    tags = {"train_months": d["train_month"], "validation_month": d["validation_month"]}
    results = [train_and_log("linear_regression", {}, train_df, val_df, tags)]
    for params in CONFIG["training"]["lightgbm_grid"]:
        results.append(train_and_log("lightgbm", params, train_df, val_df, tags))

    write_results(results, len(train_df), len(val_df))
    best = min(results, key=lambda r: r["rmse"])
    version = registry.register(best["model_uri"], tags={
        **tags, "model_type": best["model_type"], "holdout_month": d["validation_month"],
        "holdout_rmse": round(best["rmse"], 4)})
    print(f"best: {best['model_type']} {best['params']} RMSE={best['rmse']:.3f} "
          f"-> registered as {registry.MODEL_NAME} v{version} @champion")
    return best


if __name__ == "__main__":
    main()
