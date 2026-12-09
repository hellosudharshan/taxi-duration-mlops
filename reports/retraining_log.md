# Retraining simulation (March -> June)

Rules: retrain if drift share >= 0.5 or RMSE > champion holdout RMSE + 10%. Challenger = same settings, trained on the previous month; both models scored on the month just monitored.

| Month | Champion | Drift share | Prediction drift | RMSE | Retrain? | Why | Challenger RMSE | Champion RMSE (same month) | Decision |
|---|---|---|---|---|---|---|---|---|---|
| 2024-03 | v1 | 0.20 | 0.023 | 4.961 | no | - | - | - | keep champion |
| 2024-04 | v1 | 0.00 | 0.019 | 5.003 | no | - | - | - | keep champion |
| 2024-05 | v1 | 0.40 | 0.031 | 5.474 | yes | RMSE 5.474 > 5.422 (champion 4.929 + 10%) | 5.316 | 5.450 | promoted v2 |
| 2024-06 | v2 | 0.20 | 0.064 | 5.248 | no | - | - | - | keep champion |
