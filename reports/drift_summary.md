# Drift summary

Champion v1 (trained on 2024-01, holdout RMSE 4.9293) compared with each production month.
Drift method: Evidently defaults (Wasserstein distance for numeric columns, Jensen-Shannon for zone ids; threshold 0.1).

| Month | Champion | Drifted features | Drift share | Prediction drift | RMSE | MAE |
|---|---|---|---|---|---|---|
| 2024-03 | v1 | 1/5 | 0.20 | 0.023 | 4.961 | 3.018 |
| 2024-04 | v1 | 0/5 | 0.00 | 0.019 | 5.003 | 3.060 |
| 2024-05 | v1 | 2/5 | 0.40 | 0.031 | 5.474 | 3.355 |
| 2024-06 | v1 | 3/5 | 0.60 | 0.051 | 5.372 | 3.299 |
