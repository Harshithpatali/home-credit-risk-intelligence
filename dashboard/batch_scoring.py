"""Batch prediction result formatting for the Streamlit dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd


def risk_categories(
    probabilities: np.ndarray | list[float],
    low_cutoff: float = 0.20,
    high_cutoff: float = 0.50,
) -> np.ndarray:
    """Return display-only low/medium/high probability groups."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1:
        raise ValueError("Probabilities must be a one-dimensional sequence.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not 0 <= low_cutoff < high_cutoff <= 1:
        raise ValueError("Cutoffs must satisfy 0 <= low_cutoff < high_cutoff <= 1.")
    return np.select(
        [values < low_cutoff, values < high_cutoff],
        ["Low", "Medium"],
        default="High",
    )


def relative_probability_groups(probabilities: np.ndarray | list[float]) -> np.ndarray:
    """Rank applicants into upload-relative thirds without changing probabilities.

    These groups describe relative position within the current batch only. They
    are not validated lending-risk bands or policy thresholds.
    """
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1:
        raise ValueError("Probabilities must be a one-dimensional sequence.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if len(values) == 0:
        return np.asarray([], dtype=object)

    percentile_rank = pd.Series(values).rank(method="average", pct=True).to_numpy()
    return np.select(
        [percentile_rank <= (1.0 / 3.0), percentile_rank <= (2.0 / 3.0)],
        ["Lower third", "Middle third"],
        default="Upper third",
    )


def build_batch_results(
    inputs: pd.DataFrame,
    probabilities: np.ndarray | list[float],
    low_cutoff: float = 0.20,
    high_cutoff: float = 0.50,
) -> pd.DataFrame:
    """Build a probability-only customer result table.

    Confidence proxy is max(p, 1-p), a distance-from-50% score. It is not
    a statistical confidence interval or model-uncertainty estimate.
    Predicted class labels and TARGET labels are deliberately not included.
    """
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1:
        raise ValueError("Probabilities must be a one-dimensional sequence.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if len(inputs) != len(values):
        raise ValueError("Input row count and prediction count do not match.")

    if "SK_ID_CURR" in inputs.columns:
        customer_ids = inputs["SK_ID_CURR"].to_numpy()
    else:
        customer_ids = np.asarray([f"Row {i + 1}" for i in range(len(inputs))], dtype=object)

    confidence = np.maximum(values, 1.0 - values) * 100.0
    return pd.DataFrame({
        "Customer ID": customer_ids,
        "Predicted probability": values,
        "Confidence proxy (%)": confidence,
        "Absolute probability band": risk_categories(values, low_cutoff, high_cutoff),
        "Relative probability group": relative_probability_groups(values),
        "_row_index": np.arange(len(inputs), dtype=int),
    })
