# Training results

Train: 2024-01 (54,331 trips) | validation: 2024-02 (51,472 trips) | target: trip duration in minutes

| Model | Params | Val RMSE | Val MAE |
|---|---|---|---|
| lightgbm | num_leaves=63, learning_rate=0.1, n_estimators=200 | 4.929 | 3.008 |
| lightgbm | num_leaves=31, learning_rate=0.05, n_estimators=400 | 4.936 | 3.019 |
| lightgbm | num_leaves=31, learning_rate=0.1, n_estimators=200 | 4.937 | 3.020 |
| lightgbm | num_leaves=127, learning_rate=0.05, n_estimators=400 | 4.956 | 3.016 |
| linear_regression | - | 5.750 | 3.566 |
