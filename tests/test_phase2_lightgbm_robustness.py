import numpy as np
import pandas as pd
import pytest

from scripts.phase2_lightgbm_robustness import (
    CANDIDATES, mean_t_interval, repeated_fold_splits, segment_metrics,
)


def test_candidates_are_exact_baseline_and_lambda_ten():
    assert CANDIDATES["baseline"] == {}
    assert CANDIDATES["reg_lambda_10"] == {"reg_lambda": 10.0}


def test_repeated_splits_are_paired_and_cover_each_row_once_per_repeat():
    x = pd.DataFrame({"x": np.arange(120)})
    y = pd.Series([0] * 90 + [1] * 30)
    splits = repeated_fold_splits(x, y)
    assert len(splits) == 15
    for repeat in range(5):
        validation = np.concatenate([
            splits[repeat * 3 + fold][1] for fold in range(3)
        ])
        assert sorted(validation.tolist()) == list(range(len(y)))


def test_mean_t_interval_contains_mean_and_reports_five_repeats():
    result = mean_t_interval([0.001, 0.002, 0.003, 0.002, 0.004])
    assert result["lower"] < result["mean"] < result["upper"]
    assert result["n_repeats"] == 5
    assert result["confidence"] == 0.95


def test_segment_metrics_skip_small_groups_and_report_calibration():
    x = pd.DataFrame({
        "NAME_INCOME_TYPE": ["Working"] * 120 + ["Other"] * 20
    })
    y = np.array([0] * 100 + [1] * 20 + [0] * 15 + [1] * 5)
    p = np.full(len(y), 0.12)
    rows = segment_metrics(x, y, p, "baseline")
    assert len(rows) == 1
    assert rows[0]["segment"] == "Working"
    assert rows[0]["rows"] == 120
    assert rows[0]["calibration_gap"] == pytest.approx(0.12 - (20 / 120))
