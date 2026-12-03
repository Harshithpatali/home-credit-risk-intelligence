import numpy as np
import pandas as pd

from scripts.phase2_lightgbm_diagnostics import (
    best_f1_threshold, calibration_bins, decile_table, probability_metrics,
    normalize_tree_shap_contributions, phase2_development_indices,
    replace_infinite_values, build_pipeline, BASE_PARAMS, CONFIGS,
    compute_explanation_importance,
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
        "baseline_reproduction", "regularized", "shallow_trees",
        "higher_capacity", "balanced_class_weight", "bagged_regularized",
    }
    assert BASE_PARAMS["subsample"] < 1
    assert BASE_PARAMS["subsample_freq"] == 1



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



def test_notebook_application_features_preserve_sentinel_semantics():
    from scripts.phase2_notebook_feature_comparison import add_notebook_application_features

    frame = pd.DataFrame({
        "AMT_CREDIT": [100.0, 200.0],
        "AMT_INCOME_TOTAL": [50.0, 100.0],
        "AMT_ANNUITY": [10.0, 20.0],
        "AMT_GOODS_PRICE": [90.0, 180.0],
        "DAYS_BIRTH": [-3652.5, -7305.0],
        "DAYS_EMPLOYED": [-365.25, 365243],
        "EXT_SOURCE_1": [0.1, np.nan],
        "EXT_SOURCE_2": [0.2, 0.4],
        "EXT_SOURCE_3": [0.3, 0.6],
        "CNT_FAM_MEMBERS": [2.0, 4.0],
    })
    augmented, added = add_notebook_application_features(frame)
    assert "CREDIT_INCOME_RATIO" in added
    assert augmented.loc[0, "CREDIT_INCOME_RATIO"] == 2.0
    assert augmented.loc[0, "AGE_YEARS"] == 10.0
    assert pd.isna(augmented.loc[1, "EMPLOYMENT_YEARS"])
    assert augmented.loc[1, "EMPLOYMENT_SENTINEL_FLAG"] == 1
    assert augmented["DAYS_EMPLOYED"].iloc[1] == 365243



def test_phase2_development_split_excludes_the_original_holdout():
    y = pd.Series(np.tile([0, 1], 5000))
    development, holdout = phase2_development_indices(y)
    assert len(development) == 8000
    assert len(holdout) == 2000
    assert set(development).isdisjoint(set(holdout))
    assert set(development) | set(holdout) == set(range(len(y)))
    assert abs(y.iloc[development].mean() - y.mean()) < 0.005


def test_infinite_numeric_values_are_converted_to_missing_only_in_model_copy():
    frame = pd.DataFrame({"ratio": [1.0, np.inf, -np.inf], "category": ["a", "b", "c"]})
    cleaned, counts = replace_infinite_values(frame)
    assert counts == {"ratio": 2}
    assert cleaned["ratio"].iloc[0] == 1.0
    assert cleaned["ratio"].iloc[1:].isna().all()
    assert np.isinf(frame["ratio"].iloc[1])
    assert cleaned["category"].tolist() == frame["category"].tolist()


def test_preprocessor_handles_all_missing_numeric_and_categorical_features():
    frame = pd.DataFrame({
        "numeric": [1.0, np.nan, 3.0, 4.0],
        "empty_numeric": [np.nan, np.nan, np.nan, np.nan],
        "category": ["a", None, "b", "a"],
        "empty_category": [None, None, None, None],
    })
    target = np.array([0, 1, 0, 1])
    pipeline = build_pipeline(frame, overrides={"n_estimators": 10}, seed=7)
    pipeline.fit(frame, target)
    probabilities = pipeline.predict_proba(frame)[:, 1]
    assert np.isfinite(probabilities).all()
    transformed = pipeline.named_steps["preprocess"].transform(frame)
    assert transformed.shape[1] == len(
        pipeline.named_steps["preprocess"].get_feature_names_out()
    )



def test_tree_shap_normalizer_accepts_scipy_sparse_output():
    from scipy.sparse import csr_matrix

    expected = np.arange(15, dtype=float).reshape(3, 5)
    actual = normalize_tree_shap_contributions(csr_matrix(expected), 4)
    assert np.array_equal(actual, expected)
    assert actual.shape == (3, 5)


def test_tree_shap_normalizer_accepts_binary_list_of_sparse_class_outputs():
    from scipy.sparse import csr_matrix

    negative_class = np.zeros((3, 5), dtype=float)
    positive_class = np.arange(15, dtype=float).reshape(3, 5)
    actual = normalize_tree_shap_contributions(
        [csr_matrix(negative_class), csr_matrix(positive_class)], 4
    )
    assert np.array_equal(actual, positive_class)



def test_tree_shap_scalar_result_uses_explicit_gain_fallback():
    class ScalarShapBooster:
        def predict(self, data, pred_contrib=False):
            assert isinstance(data, np.ndarray)
            assert data.ndim == 2
            assert pred_contrib is True
            return np.asarray(0.0)

        def feature_importance(self, importance_type="gain"):
            assert importance_type == "gain"
            return np.array([1.5, 3.0, 0.5])

    matrix = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
    table, method, error = compute_explanation_importance(
        ScalarShapBooster(), matrix, ["a", "b", "c"]
    )
    assert method == "lightgbm_gain_fallback"
    assert "TreeSHAP shape ()" in error
    assert table.iloc[0]["transformed_feature"] == "b"
    assert table.iloc[0]["gain_importance"] == 3.0
    assert table["mean_absolute_shap"].isna().all()
    assert table["importance_method"].eq("lightgbm_gain_fallback").all()


def test_tree_shap_dense_result_produces_native_shap_importance():
    class ValidShapBooster:
        def predict(self, data, pred_contrib=False):
            assert isinstance(data, np.ndarray)
            assert data.flags["C_CONTIGUOUS"]
            assert pred_contrib is True
            return np.array([[0.2, -0.1, 0.05], [0.4, 0.3, -0.02]])

        def feature_importance(self, importance_type="gain"):
            return np.array([4.0, 5.0])

    table, method, error = compute_explanation_importance(
        ValidShapBooster(), np.array([[1.0, 2.0], [2.0, 3.0]]), ["a", "b"]
    )
    assert method == "lightgbm_native_treeshap"
    assert error is None
    assert table.iloc[0]["transformed_feature"] == "a"
    assert np.isclose(table.iloc[0]["mean_absolute_shap"], 0.3)
    assert table["importance_method"].eq("lightgbm_native_treeshap").all()


def test_tree_shap_scalar_is_rejected_by_shape_normalizer():
    import pytest
    with pytest.raises(ValueError, match="TreeSHAP shape"):
        normalize_tree_shap_contributions(np.asarray(0.0), feature_count=979)
