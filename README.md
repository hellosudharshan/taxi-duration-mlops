# taxi-duration-mlops

[![CI](https://github.com/hellosudharshan/taxi-duration-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/hellosudharshan/taxi-duration-mlops/actions/workflows/ci.yml)
[![Full pipeline (real data)](https://github.com/hellosudharshan/taxi-duration-mlops/actions/workflows/pipeline.yml/badge.svg)](https://github.com/hellosudharshan/taxi-duration-mlops/actions/workflows/pipeline.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-style ML system that predicts **NYC taxi trip duration** and covers the whole model
lifecycle: **train → track → register → serve → monitor → retrain**.

Experiments and models are tracked in **MLflow**, the model is served with **FastAPI**, data drift
is monitored month by month with **Evidently**, and retraining is triggered automatically when
drift or error crosses a threshold. Everything runs locally at zero cost: no cloud, no accounts,
no API keys.

## The problem

A model trained once slowly goes stale: trips, traffic and city patterns change month by month.
The questions a real ML team has to answer are not only "how accurate is the model today?" but:

- Which experiment produced the model in production, and with which settings?
- How does the serving code build exactly the same features as training?
- How do we notice that the incoming data or the error has changed?
- When do we retrain, and how do we make sure the new model is actually better before we switch?

This project answers each of these with a small, readable implementation.

## Architecture

```mermaid
flowchart LR
    D[(NYC TLC green taxi<br/>monthly Parquet)] --> T[train.py<br/>baseline + LightGBM search]
    T -->|params, RMSE, MAE,<br/>model artifacts| M[(MLflow tracking<br/>SQLite + mlruns/)]
    T -->|best model| R[(MLflow Model Registry<br/>taxi-duration@champion)]
    R -->|load champion at startup| A[FastAPI api.py<br/>/predict /health /model-info]
    A -->|every prediction| L[(logs/predictions.jsonl)]
    D -->|production months<br/>Mar to Jun| MO[monitor.py<br/>Evidently]
    R --> MO
    MO -->|drift share, prediction drift,<br/>RMSE per month| RT{retrain.py<br/>thresholds crossed?}
    RT -- yes --> C[train challenger<br/>on previous month]
    C -->|same holdout month| CMP{challenger RMSE<br/>&lt; champion RMSE?}
    CMP -- yes --> R
    CMP -- no --> K[keep champion]
    MO -.HTML.-> H[reports/drift_month.html]
```

Data: January 2024 for training, February for validation, March to June as "production" months.

## Run it in 3 commands

You need Python 3.12 and `make` (on Windows, use Git Bash). Docker is optional.

```bash
git clone https://github.com/hellosudharshan/taxi-duration-mlops && cd taxi-duration-mlops
make setup && make data && make train      # venv, download 6 months (~8 MB), train + register
make serve                                 # API on http://localhost:8000 (docs at /docs)
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"PULocationID": 43, "DOLocationID": 151, "trip_distance": 1.8, "pickup_datetime": "2024-03-05T08:30:00"}'
# {"predicted_duration_min":[11.06],"model_version":"1"}
```

| Command | What it does |
|---|---|
| `make setup` | Create `.venv` and install the pinned `requirements.txt` |
| `make data` | Download the TLC months listed in `config.yaml` |
| `make train` | Baseline + LightGBM search, log to MLflow, register the best model as `champion` |
| `make serve` | FastAPI app (loads `taxi-duration@champion`) |
| `make mlflow-ui` | MLflow UI on http://localhost:5000 |
| `make monitor` | Evidently report for every production month + `reports/drift_summary.md` |
| `make simulate` | March → June month by month: monitor, decide, maybe retrain and promote |
| `make test` / `make lint` | pytest / ruff |

With Docker: `make train` first, then `docker compose up --build` (API on :8000, MLflow UI on
:5000). The containers read `mlflow.db` and `mlruns/` from the project folder.

## Results (real runs on the real data)

All numbers below come from the [Full pipeline (real data)](.github/workflows/pipeline.yml)
workflow, which runs `make setup`, `data`, `train`, `serve` (with real `curl` requests),
`monitor`, `simulate` and `test` on GitHub Actions. The files are copied unchanged from that run.

### Training (`reports/training_results.md`)

Train: 2024-01 (54,331 trips) | validation: 2024-02 (51,472 trips) | target: trip duration in minutes

| Model | Params | Val RMSE | Val MAE |
|---|---|---|---|
| **lightgbm** (champion v1) | num_leaves=63, learning_rate=0.1, n_estimators=200 | **4.929** | **3.008** |
| lightgbm | num_leaves=31, learning_rate=0.05, n_estimators=400 | 4.936 | 3.019 |
| lightgbm | num_leaves=31, learning_rate=0.1, n_estimators=200 | 4.937 | 3.020 |
| lightgbm | num_leaves=127, learning_rate=0.05, n_estimators=400 | 4.956 | 3.016 |
| linear_regression (baseline) | - | 5.750 | 3.566 |

LightGBM cuts the error by about 14% (RMSE) and 16% (MAE) compared with the linear baseline.
The hyperparameter search barely matters (4.929 vs 4.956): the features are the limit, not the tuning.

### Drift, March to June (`reports/drift_summary.md`)

Champion v1 (trained on January) compared with each production month, Evidently defaults
(Wasserstein distance for numeric columns, Jensen-Shannon for zone ids, threshold 0.1):

| Month | Drifted features | Drift share | Prediction drift | RMSE | MAE |
|---|---|---|---|---|---|
| 2024-03 | 1/5 | 0.20 | 0.023 | 4.961 | 3.018 |
| 2024-04 | 0/5 | 0.00 | 0.019 | 5.003 | 3.060 |
| 2024-05 | 2/5 | 0.40 | 0.031 | 5.474 | 3.355 |
| 2024-06 | 3/5 | 0.60 | 0.051 | 5.372 | 3.299 |

The January model degrades as the months move away from winter: RMSE goes from 4.93 to 5.47 in
May, and by June 3 of the 5 features have drifted.

### Retraining simulation (`reports/retraining_log.md`)

Rules (`config.yaml`): retrain if drift share ≥ 0.5 **or** RMSE more than 10% above the champion's
holdout RMSE. The challenger uses the champion's settings, is trained on the previous month, and
both models are scored on the month just monitored.

| Month | Champion | Drift share | RMSE | Retrain? | Why | Challenger RMSE | Champion RMSE (same month) | Decision |
|---|---|---|---|---|---|---|---|---|
| 2024-03 | v1 | 0.20 | 4.961 | no | - | - | - | keep champion |
| 2024-04 | v1 | 0.00 | 5.003 | no | - | - | - | keep champion |
| 2024-05 | v1 | 0.40 | 5.474 | **yes** | RMSE 5.474 > 5.422 (4.929 + 10%) | **5.316** | 5.450 | **promoted v2** |
| 2024-06 | v2 | 0.20 | 5.248 | no | - | - | - | keep champion |

**Retraining fired in May**, because of the error, not the drift share. The challenger (trained on
April) beat the January champion on May data (5.316 vs 5.450) and was promoted to `champion` v2. In
June, v2 is compared with *its own* training month (April): drift share drops from 0.60 (against
January) to 0.20, and no retrain is needed.

## Screenshots

All taken during the real-data run.

**MLflow: training runs** (baseline, 4 LightGBM runs, and the retrain run that became v2)

![MLflow runs](docs/images/mlflow_runs.png)

**MLflow Model Registry**: v1 from `make train`, v2 promoted by the simulation, `@champion` alias

![MLflow registry](docs/images/mlflow_registry.png)

**Evidently drift report**: June against the training data of champion v2 (April)

![Drift report](docs/images/drift_report.png)

**FastAPI docs** (`/docs`)

![FastAPI docs](docs/images/fastapi_docs.png)

## Project layout

```
config.yaml        months, MLflow names, LightGBM grid, drift/RMSE thresholds
src/
  config.py        loads config.yaml, MLflow tracking URI, telemetry off
  data.py          downloads the TLC Parquet files
  features.py      clean (1-60 min), add_features (zone pair, distance, hour, weekday), pipeline
  train.py         baseline + LightGBM search, MLflow logging, register the best model
  registry.py      register, move the champion alias, load the champion
  api.py           FastAPI: /predict, /health, /model-info, prediction log
  monitor.py       Evidently: data drift, prediction drift, RMSE/MAE per month
  retrain.py       retrain decision, challenger vs champion, promotion, `make simulate`
tests/             features (incl. a training/serving skew test), API with a dummy model, retrain rules
scripts/           screenshots for this README
.github/workflows/ ci.yml (lint, tests, sample training) and pipeline.yml (full real-data run + Docker)
```

## Design choices

- **One feature function for training and serving** (`features.add_features`). The API builds
  features from the raw request with the same code, and a test checks that both paths give
  identical features. This prevents training/serving skew.
- **The registry is the contract.** The API, monitoring and retraining never pick a run; they
  load `taxi-duration@champion`. Promotion means moving an alias, and rollback means moving it back.
- **Fair champion/challenger comparison.** Both models are scored on a month neither was trained on.
- **Safe model files.** MLflow 3 saves scikit-learn models with `skops` instead of pickle, so the
  custom feature function and LightGBM classes are explicitly listed as trusted types.
- **Nothing leaves the machine.** MLflow uses a local SQLite file, and MLflow's telemetry is
  switched off in `src/config.py`.

## Limitations

- **Monthly batch monitoring.** The API logs every prediction, but drift is computed on monthly
  files, not on the live log. Actual durations are only known after the trip, so RMSE always lags.
- **Retraining uses one month of data** (the previous one) and the champion's hyperparameters; no
  new search. Evidently compares up to 20,000 sampled rows per month, while the promotion check
  scores the full month, so the two RMSE values for May differ slightly (5.474 vs 5.450).
- **Drift thresholds are hand-set** (0.5 share, +10% RMSE). They work for this data; in practice
  they should be tuned on history so that alerts are rare and meaningful.
- **Simple features.** No weather, holidays or traffic, which is why tuning helped so little.
- The SQLite + local `mlruns/` setup is for one machine, not a team.

## Next steps

- **Scheduling:** run `monitor → retrain` monthly with Airflow or Prefect instead of `make simulate`.
- **Cloud deployment:** MLflow on a server with S3/GCS artifacts; the API on ECS, Cloud Run or a
  SageMaker / Vertex AI endpoint; the champion alias stays the deployment contract.
- **Feature store** (e.g. Feast) for features shared by training and serving at scale.
- **Monitoring from the prediction log**, plus delayed ground truth joined by trip id.
- **Canary / shadow deployment** of the challenger before a full switch.

## Data and license

Data: [NYC Taxi & Limousine Commission trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
(public). The data is downloaded by `make data` and never committed. Code: [MIT](LICENSE).
