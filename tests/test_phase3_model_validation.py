import numpy as np

from scripts.phase3_model_validation import (
    best_f1_threshold,
    cross_fitted_thresholds,
    equal_frequency_bins,
    pairwise_rank_stability,
    risk_deciles,
    wilson_interval,
)


def test_wilson_interval_contains_observed_rate():
    low, high = wilson_interval(8, 100)
    assert low is not None and high is not None
    assert low <= 0.08 <= high


def test_equal_frequency_calibration_bins_cover_all_rows():
    y = np.array([0, 1] * 50)
    p = np.linspace(0.01, 0.99, 100)
    bins = equal_frequency_bins(y, p, n_bins=10)
    assert len(bins) == 10
    assert bins["n"].sum() == 100
    assert bins["events"].sum() == 50
    assert (bins["observed_rate_ci95_low"] <= bins["observed_positive_rate"]).all()
    assert (bins["observed_rate_ci95_high"] >= bins["observed_positive_rate"]).all()


def test_risk_decile_one_is_highest_predicted_risk():
    y = np.array([0, 1] * 50)
    p = np.linspace(0.01, 0.99, 100)
    table = risk_deciles(y, p, repeat=1)
    assert table.iloc[0]["risk_decile"] == 1
    assert table.iloc[0]["mean_predicted_probability"] > table.iloc[-1]["mean_predicted_probability"]
    assert np.isclose(table["event_capture_pct"].sum(), 100.0)


def test_threshold_is_selected_from_supplied_data():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    threshold, fit_f1 = best_f1_threshold(y, p)
    assert 0.3 <= threshold <= 0.9
    assert fit_f1 > 0.8


def test_cross_fitted_thresholds_produce_one_validation_prediction_per_row():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.6, 0.8, 0.3, 0.7, 0.2, 0.9, 0.4, 0.8, 0.1, 0.6])
    folds = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    rows, predictions, fixed, crossfit = cross_fitted_thresholds(y, p, folds, repeat=1)
    assert len(rows) == 3
    assert predictions.shape == y.shape
    assert set(rows["fold"]) == {1, 2, 3}
    assert crossfit["threshold_rule"].startswith("per-fold")
    assert fixed["threshold"] == 0.5


def test_identical_repeat_rankings_have_full_stability():
    p = np.linspace(0.01, 0.99, 100)
    matrix = np.column_stack([p, p, p])
    result = pairwise_rank_stability(matrix)
    assert np.isclose(result["mean_spearman"], 1.0)
    assert np.isclose(result["mean_top10_overlap_pct_of_top10"], 100.0)
    assert np.isclose(result["mean_top10_jaccard"], 1.0)
