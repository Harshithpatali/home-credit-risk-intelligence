import numpy as np
import pandas as pd
import pytest

from scripts.phase2_lightgbm_diagnostics import BASE_PARAMS, SEED
from scripts.phase2_lightgbm_tuning import (
    CONFIGS, build_experiment_params, _fold_summary,
)


def test_second_round_keeps_the_original_baseline_unchanged():
    assert CONFIGS["baseline_reference"] == {}
    assert BASE_PARAMS["learning_rate"] == 0.035
    assert BASE_PARAMS["n_estimators"] == 650
    assert BASE_PARAMS["num_leaves"] == 31
    assert BASE_PARAMS["min_child_samples"] == 100
    assert BASE_PARAMS["class_weight"] is None


def test_learning_rate_experiments_use_adjusted_estimator_counts():
    assert CONFIGS["learning_rate_002_estimators_1100"] == {
        "learning_rate": 0.02, "n_estimators": 1100,
    }
    assert CONFIGS["learning_rate_005_estimators_450"] == {
        "learning_rate": 0.05, "n_estimators": 450,
    }


@pytest.mark.parametrize("multiplier", [1.0, 1.5, 2.0])
def test_scale_pos_weight_is_calculated_from_training_fold(multiplier):
    y_train = pd.Series([0] * 8 + [1] * 2)
    params = build_experiment_params(
        {"scale_pos_weight_multiplier": multiplier}, y_train
    )
    assert params["scale_pos_weight"] == pytest.approx(4.0 * multiplier)
    assert params["class_weight"] is None
    assert "scale_pos_weight_multiplier" not in params


def test_scale_pos_weight_rejects_single_class_training_fold():
    with pytest.raises(ValueError, match="Both target classes"):
        build_experiment_params(
            {"scale_pos_weight_multiplier": 1.5}, np.zeros(10, dtype=int)
        )


def test_parameter_families_are_tested_independently():
    assert CONFIGS["row_subsample_070"] == {"subsample": 0.70}
    assert CONFIGS["row_subsample_095"] == {"subsample": 0.95}
    assert CONFIGS["feature_subsample_070"] == {"colsample_bytree": 0.70}
    assert CONFIGS["feature_subsample_095"] == {"colsample_bytree": 0.95}
    assert CONFIGS["reg_alpha_05"] == {"reg_alpha": 0.5}
    assert CONFIGS["reg_lambda_10"] == {"reg_lambda": 10.0}


def test_fold_summary_reports_dispersion_and_range():
    rows = [
        {"pr_auc": 0.20, "roc_auc": 0.70, "brier": 0.08, "log_loss": 0.30},
        {"pr_auc": 0.30, "roc_auc": 0.80, "brier": 0.06, "log_loss": 0.20},
        {"pr_auc": 0.25, "roc_auc": 0.75, "brier": 0.07, "log_loss": 0.25},
    ]
    summary = _fold_summary(rows)
    assert summary["pr_auc"]["mean"] == pytest.approx(0.25)
    assert summary["pr_auc"]["min"] == pytest.approx(0.20)
    assert summary["pr_auc"]["max"] == pytest.approx(0.30)
    assert summary["pr_auc"]["std"] > 0
