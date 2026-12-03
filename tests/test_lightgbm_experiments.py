import numpy as np
import pandas as pd

from scripts.lightgbm_experiments import choose_threshold, quality_columns


def test_feature_quality_filters_use_observed_training_data():
    x = pd.DataFrame({
        "useful": list(range(1000)),
        "constant": [7] * 1000,
        "almost_empty": [np.nan] * 999 + [1],
        "rare_levels_but_covered": [i % 4 for i in range(1000)],
    })
    assert quality_columns(x, "baseline") == list(x.columns)
    assert quality_columns(x, "drop_very_high_missing") == [
        "useful", "rare_levels_but_covered"
    ]
    assert quality_columns(x, "drop_low_information") == [
        "useful", "rare_levels_but_covered"
    ]


def test_threshold_is_finite_and_inside_probability_range():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.10, 0.20, 0.55, 0.70, 0.90])
    threshold = choose_threshold(y, p)
    assert np.isfinite(threshold)
    assert 0.0 <= threshold <= 1.0
