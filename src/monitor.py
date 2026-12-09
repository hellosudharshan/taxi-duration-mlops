"""Monitoring with Evidently: compare each production month with the training data.

    python -m src.monitor        (or: make monitor)

For every production month (config.yaml) and the current champion:
- data drift per feature (PULocationID, DOLocationID, trip_distance, hour, dow)
- prediction drift (did the distribution of predictions move?)
- RMSE and MAE, once the actual durations of that month are known

Writes reports/drift_<month>.html (full Evidently report) and reports/drift_summary.md.
"""

import warnings

import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.metrics import MAE, RMSE, ValueDrift
from evidently.presets import DataDriftPreset

from src import registry
from src.config import CONFIG, REPORTS_DIR, month_path
from src.features import FEATURES, TARGET, load_month

warnings.filterwarnings("ignore")

DRIFT_COLUMNS = ["PULocationID", "DOLocationID", "trip_distance", "hour", "dow"]
CATEGORICAL = ["PULocationID", "DOLocationID"]  # zone ids are labels, not numbers

DEFINITION = DataDefinition(
    numerical_columns=["trip_distance", "hour", "dow", TARGET, "prediction"],
    categorical_columns=CATEGORICAL,
    regression=[Regression(target=TARGET, prediction="prediction")],
)


def scored(model, months: list[str]) -> pd.DataFrame:
    """Load month(s), add the model's predictions, keep the columns Evidently needs."""
    max_rows = CONFIG["monitoring"]["max_rows"]
    df = pd.concat([load_month(month_path(m), sample=max_rows) for m in months])
    df["prediction"] = model.predict(df[FEATURES])
    df[CATEGORICAL] = df[CATEGORICAL].astype(str)
    return df[DRIFT_COLUMNS + [TARGET, "prediction"]].reset_index(drop=True)


def _value(result: dict, prefix: str):
    value = next(m["value"] for m in result["metrics"] if m["metric_name"].startswith(prefix))
    return value["mean"] if isinstance(value, dict) and "mean" in value else value  # MAE


def monitor_month(month: str, model, reference: pd.DataFrame, version: str) -> dict:
    current = scored(model, [month])
    report = Report([DataDriftPreset(columns=DRIFT_COLUMNS), ValueDrift(column="prediction"),
                     RMSE(), MAE()])
    snapshot = report.run(Dataset.from_pandas(current, data_definition=DEFINITION),
                          Dataset.from_pandas(reference, data_definition=DEFINITION))
    REPORTS_DIR.mkdir(exist_ok=True)
    html = REPORTS_DIR / f"drift_{month}.html"
    snapshot.save_html(str(html))

    result = snapshot.dict()
    drifted = _value(result, "DriftedColumnsCount")
    prediction_drift = float(_value(result, "ValueDrift(column=prediction"))
    return {
        "month": month,
        "champion_version": version,
        "rows": len(current),
        "drifted_columns": int(drifted["count"]),
        "drift_share": round(float(drifted["share"]), 3),
        "prediction_drift": round(prediction_drift, 3),  # Wasserstein distance (normed)
        "prediction_drift_detected": prediction_drift >= 0.1,  # Evidently's default
        "rmse": round(float(_value(result, "RMSE(")), 3),
        "mae": round(float(_value(result, "MAE(")), 3),
        "report": html.name,
    }


def summary_table(rows: list[dict]) -> str:
    header = "| Month | Champion | Drifted features | Drift share | Prediction drift | RMSE | MAE |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for r in rows:
        flag = " (detected)" if r["prediction_drift_detected"] else ""
        lines.append(f"| {r['month']} | v{r['champion_version']} | "
                     f"{r['drifted_columns']}/{len(DRIFT_COLUMNS)} | {r['drift_share']:.2f} | "
                     f"{r['prediction_drift']:.3f}{flag} | {r['rmse']:.3f} | {r['mae']:.3f} |")
    return "\n".join(lines)


def main() -> list[dict]:
    model, info = registry.load_champion()
    train_months = info["tags"]["train_months"].split(",")
    reference = scored(model, train_months)
    rows = []
    for month in CONFIG["data"]["production_months"]:
        rows.append(monitor_month(month, model, reference, info["version"]))
        print(f"{month}: drift share {rows[-1]['drift_share']:.2f}, "
              f"prediction drift {rows[-1]['prediction_drift']:.3f}, RMSE {rows[-1]['rmse']:.3f}")

    text = (f"# Drift summary\n\nChampion v{info['version']} "
            f"(trained on {', '.join(train_months)}, holdout RMSE "
            f"{info['tags'].get('holdout_rmse')}) compared with each production month."
            "\nDrift method: Evidently defaults (Wasserstein distance for numeric columns, "
            "Jensen-Shannon for zone ids; threshold 0.1).\n\n" + summary_table(rows) + "\n")
    (REPORTS_DIR / "drift_summary.md").write_text(text)
    print(text)
    return rows


if __name__ == "__main__":
    main()
