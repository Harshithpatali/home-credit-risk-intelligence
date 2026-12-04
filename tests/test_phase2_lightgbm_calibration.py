import numpy as np
import pandas as pd
import pytest

from scripts.phase2_lightgbm_calibration import (
    audit_candidate, build_report, calibration_intercept_slope,
    crossfit_calibrators, threshold_cost_curve,
)


def test_crossfit_calibrators_return_finite_probabilities():
    rng = np.random.default_rng(12)
    x = rng.normal(size=1000)
    p = 1 / (1 + np.exp(-x))
    y = (rng.random(1000) < p).astype(int)
    result = crossfit_calibrators(y, p)
    assert set(result) == {"sigmoid", "isotonic"}
    for values in result.values():
        assert np.isfinite(values).all()
        assert ((values > 0) & (values < 1)).all()


def test_threshold_cost_ratio_prefers_more_positive_flags_as_fn_cost_rises():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.3, 0.6, 0.9])
    low = threshold_cost_curve(y, p, 1)
    high = threshold_cost_curve(y, p, 20)
    assert high["threshold"] <= low["threshold"]


def test_calibration_intercept_slope_is_finite():
    y = np.array([0, 1] * 100)
    p = np.linspace(0.01, 0.99, 200)
    result = calibration_intercept_slope(y, p)
    assert np.isfinite(result["intercept"])
    assert np.isfinite(result["slope"])


def test_build_report_requires_expected_oof_schema_and_never_promotes():
    n = 500
    rng = np.random.default_rng(9)
    y = np.tile([0, 1], n // 2)
    rng.shuffle(y)
    base = np.where(y == 1, 0.2, 0.05) + rng.normal(0, 0.015, n)
    base = np.clip(base, 0.001, 0.95)
    data = {"SK_ID_CURR": np.arange(n), "TARGET": y}
    for candidate, shift in (("baseline", 0.0), ("reg_lambda_10", 0.002)):
        for repeat in range(1, 6):
            data[f"{candidate}_repeat_{repeat}"] = np.clip(base + shift, 0.001, 0.99)
        data[f"{candidate}_mean_probability"] = np.clip(base + shift, 0.001, 0.99)
    report = build_report(pd.DataFrame(data))
    assert report["protocol"]["rows"] == n
    assert report["decision"]["production_promotion"] is False
    assert report["decision"]["status"] == "calibration_audit_complete_policy_not_approved"


def test_audit_candidate_includes_raw_and_crossfit_calibrated_methods():
    rng = np.random.default_rng(21)
    y = np.tile([0, 1], 300)
    rng.shuffle(y)
    p = np.clip(0.04 + 0.5 * y + rng.normal(0, 0.12, len(y)), 0.001, 0.999)
    result = audit_candidate(y, p, [p] * 5)
    assert set(result["metrics"]) == {"raw", "sigmoid", "isotonic"}
    assert len(result["threshold_cost_sensitivity"]) == 15
    assert len(result["repeat_level_raw_threshold_sensitivity"]) == 25


def test_vectorized_threshold_cost_matches_brute_force_reference():
    rng = np.random.default_rng(2026)
    y = rng.integers(0, 2, size=250)
    p = np.round(rng.uniform(0.001, 0.999, size=250), 3)
    for ratio in (1, 2, 5, 10, 20):
        actual = threshold_cost_curve(y, p, ratio)
        thresholds = np.unique(np.concatenate(([0.0], np.clip(p, 1e-6, 1 - 1e-6), [1.0 + 1e-6])))
        expected = []
        clipped = np.clip(p, 1e-6, 1 - 1e-6)
        for threshold in thresholds:
            pred = clipped >= threshold
            fp = int(np.sum(pred & (y == 0)))
            fn = int(np.sum((~pred) & (y == 1)))
            expected.append((float((fp + ratio * fn) / len(y)), float(threshold), fp, fn))
        best = min(expected, key=lambda row: row[0])
        assert actual["empirical_cost_per_applicant_in_fp_cost_units"] == pytest.approx(best[0])
        assert actual["threshold"] == pytest.approx(best[1])
        assert actual["false_positives"] == best[2]
        assert actual["false_negatives"] == best[3]


def test_threshold_cost_curve_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        threshold_cost_curve(np.array([0, 1]), np.array([0.2]), 2)
    with pytest.raises(ValueError):
        threshold_cost_curve(np.array([0, 2]), np.array([0.2, 0.8]), 2)
