"""Shared, schema-safe inference preparation for the Home Credit model."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

RATIO_FORMULAS = {
    "CREDIT_TO_INCOME": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
    "ANNUITY_TO_INCOME": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
    "CREDIT_TO_ANNUITY": ("AMT_CREDIT", "AMT_ANNUITY"),
    "GOODS_TO_CREDIT": ("AMT_GOODS_PRICE", "AMT_CREDIT"),
}


def is_identifier_derived_feature(name: str) -> bool:
    """Reject ID keys, DuckDB collision suffixes and ID-key aggregates."""
    value = str(name).strip().upper()
    canonical = re.sub(r"_\d+$", "", value)
    if canonical in {"SK_ID", "SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU", "TARGET"}:
        return True
    return bool(re.search(
        r"(?:^|_)SK_ID_(?:CURR|PREV|BUREAU)(?:_\d+)?_(?:MEAN|MIN|MAX|SUM|STD)$",
        value,
    ))


def find_identifier_derived_features(columns) -> list[str]:
    return [str(name) for name in columns if is_identifier_derived_feature(str(name))]


def add_application_semantic_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply documented application sentinel semantics without modifying source files.

    DAYS_EMPLOYED=365243 is not a plausible elapsed duration. Preserve its
    information in DAYS_EMPLOYED_ANOMALY and pass the derived DAYS_EMPLOYED
    value as missing to the fitted model pipeline.
    """
    data = frame.copy()
    if "DAYS_EMPLOYED" not in data.columns:
        return data

    employed = pd.to_numeric(data["DAYS_EMPLOYED"], errors="coerce")
    raw_sentinel = employed.eq(365243)
    flag_name = "DAYS_EMPLOYED_ANOMALY"
    supplied = (
        pd.to_numeric(data[flag_name], errors="coerce")
        if flag_name in data.columns
        else pd.Series(np.nan, index=data.index, dtype=float)
    )
    invalid_flags = supplied.notna() & ~supplied.isin([0, 1])
    contradictory_flags = (
        (supplied.eq(0) & raw_sentinel)
        | (supplied.eq(1) & employed.notna() & ~raw_sentinel)
    )
    inconsistent = invalid_flags | contradictory_flags
    if inconsistent.any():
        rows = np.flatnonzero(inconsistent.to_numpy())[:10].tolist()
        raise ValueError(
            f"{flag_name} conflicts with DAYS_EMPLOYED=365243 sentinel rows: {rows}"
        )
    sentinel = raw_sentinel | supplied.eq(1)
    data[flag_name] = sentinel.astype("int8")
    data["DAYS_EMPLOYED"] = employed.mask(sentinel)
    return data


def prepare_catboost_input(
    frame: pd.DataFrame, categorical_columns: list[str]
) -> pd.DataFrame:
    """Apply the CatBoost categorical missing-value contract used during training."""
    result = frame.copy()
    unknown = sorted(set(categorical_columns) - set(result.columns))
    if unknown:
        raise ValueError(f"CatBoost categorical schema mismatch: {unknown[:10]}")
    for column in result.columns:
        if column in categorical_columns:
            result[column] = (
                result[column].astype("string").fillna("__MISSING__").astype(str)
            )
        elif pd.api.types.is_bool_dtype(result[column].dtype):
            result[column] = result[column].astype("int8")
        else:
            result[column] = pd.to_numeric(result[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
    return result


def add_ratio_features(frame: pd.DataFrame, required_ratio_names: list[str]) -> pd.DataFrame:
    """Recompute approved ratios from source columns when both inputs exist."""
    data = frame.copy()
    for name in required_ratio_names:
        if name not in RATIO_FORMULAS:
            raise ValueError(f"Unsupported engineered feature: {name}")
        numerator, denominator = RATIO_FORMULAS[name]
        if numerator in data.columns and denominator in data.columns:
            den = pd.to_numeric(data[denominator], errors="coerce").replace(0, np.nan)
            num = pd.to_numeric(data[numerator], errors="coerce")
            data[name] = (num / den).replace([np.inf, -np.inf], np.nan)
        elif name not in data.columns:
            data[name] = np.nan
    return data


def prepare_features(
    frame: pd.DataFrame,
    bundle: dict,
    *,
    allow_missing_columns: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare an uploaded feature-engineered table against the exact bundle schema.

    Applicant ID and TARGET are metadata and are never model inputs. Missing
    model columns are rejected rather than silently imputed for every applicant;
    null values inside correctly named columns remain valid pipeline inputs.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Applicant input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("The uploaded file contains no applicant rows.")
    if not frame.columns.is_unique:
        raise ValueError("The uploaded file contains duplicate column names.")

    columns = [str(column) for column in bundle.get("feature_columns", [])]
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("The model bundle has an empty or duplicated feature schema.")
    contaminated = find_identifier_derived_features(columns)
    if contaminated:
        raise ValueError(
            "The model bundle contains identifier-derived inputs and is blocked from scoring: "
            f"{contaminated[:10]}. Rebuild from the corrected feature pipeline."
        )

    data = frame.copy().drop(columns=["SK_ID_CURR", "TARGET"], errors="ignore")
    data.columns = [str(column) for column in data.columns]
    data = add_application_semantic_features(data)
    data = add_ratio_features(data, [str(name) for name in bundle.get("ratio_features", [])])

    unexpected = sorted(set(data.columns) - set(columns))
    if unexpected:
        raise ValueError(
            f"Unexpected input columns ({len(unexpected)}): {unexpected[:15]}. "
            "Remove unrelated fields and upload the model's feature-engineered schema."
        )

    missing = [column for column in columns if column not in data.columns]
    if missing and not allow_missing_columns:
        raise ValueError(
            f"Input is missing {len(missing)} of {len(columns)} required model features: "
            f"{missing[:15]}. Download the populated sample or rebuild the feature-engineered CSV."
        )
    for column in missing:
        data[column] = np.nan

    data = data.reindex(columns=columns)
    if data.isna().all(axis=1).any():
        empty_rows = np.flatnonzero(data.isna().all(axis=1).to_numpy()).tolist()
        raise ValueError(
            f"Applicant rows {empty_rows[:10]} contain no usable feature values; refusing to score them."
        )
    for column in data.select_dtypes(include=["number"]).columns:
        data[column] = data[column].replace([np.inf, -np.inf], np.nan)
    return data, missing


def predict_probabilities(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Return validated class-1 probabilities, applying the declared calibrator."""
    model = bundle.get("model")
    if model is None or not hasattr(model, "predict_proba"):
        raise ValueError("Inference bundle does not contain a probability-capable model.")

    model_frame = frame
    if bundle.get("model_type") == "catboost":
        model_frame = prepare_catboost_input(
            frame, [str(column) for column in bundle.get("categorical_columns", [])]
        )
    raw_matrix = np.asarray(model.predict_proba(model_frame), dtype=float)
    if raw_matrix.ndim != 2 or raw_matrix.shape[0] != len(frame) or raw_matrix.shape[1] != 2:
        raise ValueError("Model predict_proba returned an unexpected shape.")

    classes = getattr(model, "classes_", None)
    if classes is not None:
        matching = np.flatnonzero(np.asarray(classes) == 1)
        if len(matching) != 1:
            raise ValueError("Model classes do not contain exactly one positive class labelled 1.")
        positive_index = int(matching[0])
    else:
        positive_index = 1
    raw = raw_matrix[:, positive_index]

    if bundle.get("calibration_method") == "sigmoid":
        calibrator = bundle.get("calibrator")
        if calibrator is None or not hasattr(calibrator, "predict_proba"):
            raise ValueError("Sigmoid calibration is declared but calibrator is missing.")
        clipped = np.clip(raw, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        calibrated = np.asarray(calibrator.predict_proba(logits), dtype=float)
        if calibrated.ndim != 2 or calibrated.shape[0] != len(frame) or calibrated.shape[1] != 2:
            raise ValueError("Calibrator predict_proba returned an unexpected shape.")
        calibrator_classes = getattr(calibrator, "classes_", None)
        if calibrator_classes is not None:
            calibrated_positive = np.flatnonzero(np.asarray(calibrator_classes) == 1)
            if len(calibrated_positive) != 1:
                raise ValueError("Calibrator classes do not contain exactly one positive class labelled 1.")
            probabilities = calibrated[:, int(calibrated_positive[0])]
        else:
            probabilities = calibrated[:, 1]
    else:
        probabilities = raw

    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model produced non-finite or out-of-range probabilities.")
    return probabilities
