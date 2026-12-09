"""Drift-triggered retraining with champion/challenger promotion.

    python -m src.retrain        (or: make simulate)

Simulates production from March to June, one month at a time. At the end of each
month (when the actual durations are known):

1. Monitor the month against the current champion (src/monitor.py).
2. Decide: retrain if the drift share or the RMSE increase crosses the thresholds in
   config.yaml (`should_retrain`).
3. If so, train a challenger on the PREVIOUS month with the champion's settings.
4. Compare challenger and champion on the SAME holdout: the month just monitored,
   which neither model was trained on.
5. Promote the challenger (move the `champion` alias) only if its RMSE is lower.

Every decision is printed, tagged in MLflow and written to reports/retraining_log.md.
"""

import json

import mlflow
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src import monitor, registry, train
from src.config import CONFIG, REPORTS_DIR, month_path
from src.features import FEATURES, TARGET, load_month

RULES = CONFIG["retraining"]


def previous_month(month: str) -> str:
    year, mon = map(int, month.split("-"))
    year, mon = (year - 1, 12) if mon == 1 else (year, mon - 1)
    return f"{year}-{mon:02d}"


def should_retrain(drift_share: float, rmse: float, champion_rmse: float,
                   rules: dict = RULES) -> tuple[bool, list[str]]:
    """The retrain decision. Pure function, so it is easy to unit-test."""
    reasons = []
    if drift_share >= rules["max_drift_share"]:
        reasons.append(f"drift share {drift_share:.2f} >= {rules['max_drift_share']}")
    limit = champion_rmse * (1 + rules["max_rmse_increase"])
    if rmse > limit:
        reasons.append(f"RMSE {rmse:.3f} > {limit:.3f} "
                       f"(champion {champion_rmse:.3f} + {rules['max_rmse_increase']:.0%})")
    return bool(reasons), reasons


def should_promote(challenger_rmse: float, champion_rmse: float) -> bool:
    return challenger_rmse < champion_rmse


def score(model, df) -> dict:
    pred = model.predict(df[FEATURES])
    return {"rmse": float(root_mean_squared_error(df[TARGET], pred)),
            "mae": float(mean_absolute_error(df[TARGET], pred))}


def retrain(month: str, champion, info: dict) -> dict:
    """Train a challenger on the month before `month`; compare both on `month`."""
    train_month = previous_month(month)
    holdout = load_month(month_path(month))
    train_df = load_month(month_path(train_month))

    params = {k: v for k, v in info["params"].items()
              if k not in ("model_type", "train_rows", "val_rows")}
    params = {k: json.loads(v) for k, v in params.items()}  # MLflow stores params as strings
    tags = {"train_months": train_month, "validation_month": month, "trigger": "drift"}
    challenger_run = train.train_and_log(info["params"]["model_type"], params,
                                         train_df, holdout, tags)

    champion_scores = score(champion, holdout)
    promote = should_promote(challenger_run["rmse"], champion_scores["rmse"])
    version = registry.register(challenger_run["model_uri"], promote=promote, tags={
        **tags, "model_type": info["params"]["model_type"], "holdout_month": month,
        "holdout_rmse": round(challenger_run["rmse"], 4),
        "decision": "promoted" if promote else "rejected"})
    mlflow.MlflowClient().set_tag(challenger_run["run_id"], "decision",
                                  "promoted" if promote else "rejected")
    return {"challenger_version": version, "challenger_train_month": train_month,
            "challenger_rmse": round(challenger_run["rmse"], 3),
            "champion_rmse_on_holdout": round(champion_scores["rmse"], 3),
            "promoted": promote}


def simulate() -> list[dict]:
    train.setup_mlflow()
    start = registry.reset_champion_to_trained()
    print(f"simulation starts from champion v{start} (the model from `make train`)")
    log = []
    for month in CONFIG["data"]["production_months"]:
        champion, info = registry.load_champion()
        reference = monitor.scored(champion, info["tags"]["train_months"].split(","))
        m = monitor.monitor_month(month, champion, reference, info["version"])
        champion_rmse = float(info["tags"]["holdout_rmse"])
        fire, reasons = should_retrain(m["drift_share"], m["rmse"], champion_rmse)
        entry = {**m, "retrain": fire, "reasons": reasons}
        print(f"\n== {month}: champion v{info['version']} | drift share {m['drift_share']:.2f}"
              f" | prediction drift {m['prediction_drift']:.3f} | RMSE {m['rmse']:.3f}")
        if fire:
            print("   retrain triggered: " + "; ".join(reasons))
            entry.update(retrain(month, champion, info))
            verdict = "PROMOTED" if entry["promoted"] else "rejected (champion kept)"
            print(f"   challenger v{entry['challenger_version']} "
                  f"(trained on {entry['challenger_train_month']}): "
                  f"RMSE {entry['challenger_rmse']:.3f} vs champion "
                  f"{entry['champion_rmse_on_holdout']:.3f} on {month} -> {verdict}")
        else:
            print("   no retrain: thresholds not crossed")
        log.append(entry)
    write_log(log)
    return log


def write_log(log: list[dict]) -> None:
    lines = ["# Retraining simulation (March -> June)", "",
             f"Rules: retrain if drift share >= {RULES['max_drift_share']} or RMSE > champion "
             f"holdout RMSE + {RULES['max_rmse_increase']:.0%}. Challenger = same settings, "
             "trained on the previous month; both models scored on the month just monitored.", "",
             "| Month | Champion | Drift share | Prediction drift | RMSE | Retrain? | Why |"
             " Challenger RMSE | Champion RMSE (same month) | Decision |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in log:
        why = "; ".join(e["reasons"]) or "-"
        if e["retrain"]:
            decision = (f"promoted v{e['challenger_version']}" if e["promoted"]
                        else f"rejected v{e['challenger_version']}")
            ch, cp = f"{e['challenger_rmse']:.3f}", f"{e['champion_rmse_on_holdout']:.3f}"
        else:
            decision, ch, cp = "keep champion", "-", "-"
        lines.append(f"| {e['month']} | v{e['champion_version']} | {e['drift_share']:.2f} | "
                     f"{e['prediction_drift']:.3f} | {e['rmse']:.3f} | "
                     f"{'yes' if e['retrain'] else 'no'} | {why} | {ch} | {cp} | {decision} |")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "retraining_log.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    simulate()
