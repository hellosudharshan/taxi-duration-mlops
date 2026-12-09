from src.retrain import previous_month, should_promote, should_retrain

RULES = {"max_drift_share": 0.5, "max_rmse_increase": 0.10}


def test_no_retrain_when_within_thresholds():
    assert should_retrain(drift_share=0.2, rmse=5.4, champion_rmse=5.0, rules=RULES) == (False, [])


def test_retrain_on_drift_share():
    fire, reasons = should_retrain(drift_share=0.6, rmse=5.0, champion_rmse=5.0, rules=RULES)
    assert fire and "drift share" in reasons[0]


def test_retrain_on_rmse_increase():
    fire, reasons = should_retrain(drift_share=0.0, rmse=5.6, champion_rmse=5.0, rules=RULES)
    assert fire and "RMSE" in reasons[0]


def test_rmse_exactly_at_limit_does_not_fire():
    assert should_retrain(0.0, 5.5, 5.0, RULES)[0] is False


def test_promotion_only_when_challenger_is_better():
    assert should_promote(challenger_rmse=4.9, champion_rmse=5.0)
    assert not should_promote(challenger_rmse=5.0, champion_rmse=5.0)
    assert not should_promote(challenger_rmse=5.2, champion_rmse=5.0)


def test_previous_month():
    assert previous_month("2024-03") == "2024-02"
    assert previous_month("2024-01") == "2023-12"
