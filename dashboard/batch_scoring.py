"""Batch prediction summaries and complete-export helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _validated_probabilities(probabilities: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1:
        raise ValueError("Probabilities must be a one-dimensional sequence.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    return values


def risk_categories(
    probabilities: np.ndarray | list[float],
    low_cutoff: float = 0.20,
    high_cutoff: float = 0.50,
) -> np.ndarray:
    """Return display-only absolute probability bands, not lending decisions."""
    values = _validated_probabilities(probabilities)
    if not 0 <= low_cutoff < high_cutoff <= 1:
        raise ValueError("Invalid cutoffs: require 0 <= low_cutoff < high_cutoff <= 1.")
    return np.select(
        [values < low_cutoff, values < high_cutoff],
        ["Low", "Medium"],
        default="High",
    )


def relative_probability_groups(probabilities: np.ndarray | list[float]) -> np.ndarray:
    """Rank applicants into upload-relative thirds without changing probabilities."""
    values = _validated_probabilities(probabilities)
    if len(values) == 0:
        return np.asarray([], dtype=object)
    if len(values) == 1:
        return np.asarray(["Middle third"], dtype=object)
    average_rank = pd.Series(values).rank(method="average").to_numpy()
    percentile_position = (average_rank - 1.0) / (len(values) - 1.0)
    return np.select(
        [percentile_position <= (1.0 / 3.0), percentile_position <= (2.0 / 3.0)],
        ["Lower third", "Middle third"],
        default="Upper third",
    )


def build_batch_results(
    inputs: pd.DataFrame,
    probabilities: np.ndarray | list[float],
    low_cutoff: float = 0.20,
    high_cutoff: float = 0.50,
) -> pd.DataFrame:
    """Build one row per applicant; never include observed or predicted class labels."""
    values = _validated_probabilities(probabilities)
    if len(inputs) == 0:
        raise ValueError("There are no applicants to score.")
    if len(inputs) != len(values):
        raise ValueError("Input row count and prediction count do not match.")

    if "SK_ID_CURR" in inputs.columns:
        ids = inputs["SK_ID_CURR"]
        if ids.isna().any():
            raise ValueError("SK_ID_CURR contains missing customer identifiers.")
        if ids.astype(str).duplicated().any():
            raise ValueError("SK_ID_CURR contains duplicate customer identifiers.")
        customer_ids = ids.to_numpy()
    else:
        customer_ids = np.asarray([f"Row {i + 1}" for i in range(len(inputs))], dtype=object)

    return pd.DataFrame({
        "Customer ID": customer_ids,
        "Predicted probability": values,
        "Absolute probability band": risk_categories(values, low_cutoff, high_cutoff),
        "Relative probability group": relative_probability_groups(values),
        "_row_index": np.arange(len(inputs), dtype=int),
    })


def export_batch_results(
    results: pd.DataFrame, *, expected_rows: int | None = None
) -> pd.DataFrame:
    """Export the complete batch, sorted highest probability first, without UI fields.

    ``expected_rows`` should be the number of applicants in the original upload.
    Passing it prevents a filtered group from being mistaken for a full-batch export.
    """
    required = {
        "Customer ID",
        "Predicted probability",
        "Absolute probability band",
        "Relative probability group",
        "_row_index",
    }
    missing = sorted(required - set(results.columns))
    if missing:
        raise ValueError(f"Cannot export batch results; missing fields: {missing}")
    if results.empty:
        raise ValueError("Cannot export an empty prediction batch.")
    if expected_rows is not None:
        if isinstance(expected_rows, bool) or not isinstance(expected_rows, int) or expected_rows < 1:
            raise ValueError("expected_rows must be a positive integer.")
        if len(results) != expected_rows:
            raise ValueError(
                f"Refusing to export {len(results)} of {expected_rows} applicants; "
                "the batch is filtered or incomplete."
            )
    row_indices = pd.to_numeric(results["_row_index"], errors="coerce")
    if row_indices.isna().any() or not np.isfinite(row_indices.to_numpy(dtype=float)).all():
        raise ValueError("Batch results contain invalid source-row references.")
    if not np.equal(row_indices.to_numpy(dtype=float), np.floor(row_indices.to_numpy(dtype=float))).all():
        raise ValueError("Batch results contain non-integer source-row references.")
    source_rows = row_indices.astype(int).to_numpy()
    if len(np.unique(source_rows)) != len(source_rows):
        raise ValueError("Batch results contain duplicate source-row references.")
    if set(source_rows.tolist()) != set(range(len(results))):
        raise ValueError(
            "Refusing to export a filtered or incomplete batch; every original applicant row must be present."
        )
    return (
        results.sort_values("Predicted probability", ascending=False, kind="mergesort")
        .drop(columns=["_row_index"])
        .reset_index(drop=True)
    )
