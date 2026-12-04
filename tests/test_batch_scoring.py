import numpy as np
import pandas as pd
import pytest

from dashboard.batch_scoring import build_batch_results, risk_categories


def test_risk_categories_split_low_medium_high():
    result = risk_categories([0.05, 0.20, 0.49, 0.50, 0.95])
    assert result.tolist() == ["Low", "Medium", "Medium", "High", "High"]


def test_batch_results_include_id_predicted_label_and_confidence_proxy():
    inputs = pd.DataFrame({"SK_ID_CURR": [1001, 1002], "AMT_CREDIT": [10000, 20000]})
    result = build_batch_results(inputs, [0.10, 0.80])
    assert result["Customer ID"].tolist() == [1001, 1002]
    assert result["Actual TARGET"].tolist() == ["Not available", "Not available"]
    assert result["Predicted TARGET (0.5 reference)"].tolist() == [0, 1]
    assert result["Risk category"].tolist() == ["Low", "High"]
    assert result["Confidence proxy (%)"].tolist() == pytest.approx([90.0, 80.0])
    assert result["_row_index"].tolist() == [0, 1]


def test_batch_results_preserve_actual_target_when_present():
    inputs = pd.DataFrame({"SK_ID_CURR": [11, 12], "TARGET": [0, 1]})
    result = build_batch_results(inputs, [0.2, 0.7])
    assert result["Actual TARGET"].tolist() == [0, 1]


def test_batch_results_use_row_label_when_customer_id_is_missing():
    result = build_batch_results(pd.DataFrame({"x": [1, 2]}), [0.1, 0.9])
    assert result["Customer ID"].tolist() == ["Row 1", "Row 2"]


def test_batch_results_reject_mismatched_rows_and_invalid_probability():
    with pytest.raises(ValueError, match="row count"):
        build_batch_results(pd.DataFrame({"x": [1]}), [0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        risk_categories([np.nan])
