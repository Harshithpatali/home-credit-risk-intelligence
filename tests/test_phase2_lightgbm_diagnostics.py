import numpy as np
import pandas as pd

from scripts.phase2_lightgbm_diagnostics import (
    best_f1_threshold, calibration_bins, decile_table, probability_metrics,
    normalize_tree_shap_contributions,
)


def test_oof_diagnostic_helpers_return_valid_metrics():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
    p = np.array([0.02, 0.10, 0.20, 0.55, 0.70, 0.90, 0.15, 0.80, 0.05, 0.65])
    metrics = probability_metrics(y, p)
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1
    assert metrics["brier"] >= 0
    threshold = best_f1_threshold(y, p)
    assert 0 <= threshold <= 1


def test_decile_and_calibration_tables_reconcile_rows():
    y = np.tile([0, 1], 100)
    p = np.linspace(0.001, 0.999, 200)
    deciles = decile_table(y, p)
    bins, ece = calibration_bins(y, p)
    assert deciles["applicants"].sum() == len(y)
    assert bins["count"].sum() == len(y)
    assert np.isfinite(ece) and ece >= 0


def test_baseline_and_tuning_configurations_are_lightgbm_only():
    from scripts.phase2_lightgbm_diagnostics import BASE_PARAMS, CONFIGS
    assert BASE_PARAMS["objective"] == "binary"
    assert BASE_PARAMS["class_weight"] is None
    assert set(CONFIGS) == {
        "baseline_reproduction", "regularized", "shallow_trees", "higher_capacity"
    }



def test_tree_shap_normalizer_accepts_binary_2d_and_class_aware_3d():
    expected = np.arange(15, dtype=float).reshape(3, 5)
    assert np.array_equal(normalize_tree_shap_contributions(expected, 4), expected)

    class_last = np.stack([expected - 1, expected], axis=2)
    assert np.array_equal(normalize_tree_shap_contributions(class_last, 4), expected)

    class_middle = np.stack([expected - 1, expected], axis=1)
    assert np.array_equal(normalize_tree_shap_contributions(class_middle, 4), expected)


def test_tree_shap_normalizer_rejects_ambiguous_shape():
    import pytest
    with pytest.raises(ValueError, match="TreeSHAP shape"):
        normalize_tree_shap_contributions(np.zeros((3, 4)), 4)
