import pandas as pd

from src import features


def test_clean_keeps_durations_between_1_and_60_minutes(raw_trips):
    cleaned = features.clean(raw_trips)
    assert cleaned["duration"].between(1, 60).all()
    assert len(cleaned) == len(raw_trips) - 2  # the 0.5 min and 75 min trips are gone


def test_add_features():
    row = pd.DataFrame([{"PULocationID": 43, "DOLocationID": 151, "trip_distance": 1.8,
                         "pickup_datetime": "2024-03-05T08:30:00"}])  # a Tuesday
    out = features.add_features(row).iloc[0]
    assert out["PU_DO"] == "43_151"
    assert (out["hour"], out["dow"]) == (8, 1)


def test_training_and_serving_build_identical_features(raw_trips):
    """Guards against training/serving skew: the API path must equal the training path."""
    training = features.add_features(features.clean(raw_trips))[features.FEATURES]
    api_input = features.clean(raw_trips)[["PULocationID", "DOLocationID", "trip_distance",
                                           "pickup_datetime"]]
    api_input["pickup_datetime"] = api_input["pickup_datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    serving = features.add_features(api_input)[features.FEATURES]
    pd.testing.assert_frame_equal(training.reset_index(drop=True),
                                  serving.reset_index(drop=True))


def test_pipeline_fits_and_predicts(raw_trips):
    from sklearn.linear_model import LinearRegression

    df = features.add_features(features.clean(raw_trips))
    model = features.make_pipeline(LinearRegression()).fit(df[features.FEATURES], df["duration"])
    assert len(model.predict(df[features.FEATURES].head(5))) == 5
