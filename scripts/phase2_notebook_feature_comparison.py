"""Matched-fold comparison of notebook application features vs current 456-feature set.

Only application-derived features from the research notebook are compared here.
Its historical child-table aggregations are not reused because the notebook groups
POS/CASH, credit-card and instalment rows directly by SK_ID_CURR, while the audited
source schemas key those rows by SK_ID_PREV.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

try:
    from .phase2_lightgbm_diagnostics import BASE_PARAMS, SEED, build_pipeline
except ImportError:  # Executed directly as a GitHub Actions script
    from phase2_lightgbm_diagnostics import BASE_PARAMS, SEED, build_pipeline

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
TEST_KEY = "features/latest/features_test.parquet"
N_SPLITS = 3


def add_notebook_application_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    result = frame.copy()
    candidates: dict[str, pd.Series] = {}

    def divide(numerator: str, denominator: str) -> pd.Series:
        den = result[denominator].replace(0, np.nan)
        return result[numerator] / den

    required = {
        "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY",
        "AMT_GOODS_PRICE", "DAYS_BIRTH", "DAYS_EMPLOYED",
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "CNT_FAM_MEMBERS",
    }
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"Cannot reproduce notebook features; missing columns: {missing}")

    candidates["CREDIT_INCOME_RATIO"] = divide("AMT_CREDIT", "AMT_INCOME_TOTAL")
    candidates["ANNUITY_INCOME_RATIO"] = divide("AMT_ANNUITY", "AMT_INCOME_TOTAL")
    candidates["CREDIT_ANNUITY_RATIO"] = divide("AMT_CREDIT", "AMT_ANNUITY")
    candidates["GOODS_CREDIT_RATIO"] = divide("AMT_GOODS_PRICE", "AMT_CREDIT")
    candidates["AGE_YEARS"] = -result["DAYS_BIRTH"] / 365.25
    employed = result["DAYS_EMPLOYED"].replace(365243, np.nan)
    candidates["EMPLOYMENT_YEARS"] = -employed / 365.25
    candidates["EMPLOYMENT_SENTINEL_FLAG"] = (
        result["DAYS_EMPLOYED"] == 365243
    ).astype("int8")
    ext = result[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    candidates["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    candidates["EXT_SOURCE_STD"] = ext.std(axis=1)
    candidates["INCOME_PER_PERSON"] = divide("AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS")

    added, overlaps = [], []
    for name, values in candidates.items():
        if name in result.columns:
            overlaps.append(name)
        else:
            result[name] = values.replace([np.inf, -np.inf], np.nan)
            added.append(name)
    result.attrs["overlapping_features"] = overlaps
    return result, added


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
    }


def evaluate_variant(x: pd.DataFrame, y: pd.Series, folds) -> tuple[dict, np.ndarray]:
    oof = np.full(len(y), np.nan, dtype="float64")
    fold_metrics = []
    for fold, (tr, va) in enumerate(folds, start=1):
        model = build_pipeline(x.iloc[tr], overrides={}, seed=SEED + fold)
        model.fit(x.iloc[tr], y.iloc[tr])
        p = model.predict_proba(x.iloc[va])[:, 1]
        oof[va] = p
        fold_metrics.append({"fold": fold, **metrics(y.iloc[va].to_numpy(), p)})
    if not np.isfinite(oof).all():
        raise RuntimeError("OOF predictions are incomplete.")
    return {
        "fold_metrics": fold_metrics,
        "oof_metrics": metrics(y.to_numpy(), oof),
    }, oof


def main() -> None:
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    absent = [key for key in required if not os.getenv(key)]
    if absent:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(absent)}")
    s3 = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    with tempfile.TemporaryDirectory(prefix="hc-feature-comparison-") as tmp:
        root = Path(tmp)
        train_path = root / "train.parquet"
        for key, path in ((TRAIN_KEY, train_path),):
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))
        train = pd.read_parquet(train_path)
        if "TARGET" not in train or "SK_ID_CURR" not in train:
            raise ValueError("Expected TARGET and SK_ID_CURR in labelled feature data.")
        y = train.pop("TARGET").astype("int8").reset_index(drop=True)
        ids = train.pop("SK_ID_CURR").astype("int64").reset_index(drop=True)
        baseline = train.reset_index(drop=True)
        augmented, added = add_notebook_application_features(baseline)
        overlap = augmented.attrs["overlapping_features"]
        if not added:
            raise RuntimeError("All notebook features already exist; no incremental comparison.")

        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        folds = list(splitter.split(baseline, y))
        base_result, base_oof = evaluate_variant(baseline, y, folds)
        aug_result, aug_oof = evaluate_variant(augmented, y, folds)

        delta = {
            key: aug_result["oof_metrics"][key] - base_result["oof_metrics"][key]
            for key in ("pr_auc", "roc_auc", "brier", "log_loss")
        }
        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "Notebook feature reconciliation and matched-fold comparison",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": {
                "validation": "3-fold stratified OOF; same row indices and seed for both variants",
                "model": "LightGBM; identical BASE_PARAMS and preprocessing for both variants",
                "selection_or_holdout": "No tuning or final holdout access in this comparison",
                "primary_metric": "PR-AUC",
            },
            "data": {
                "applicants": int(len(y)), "base_feature_count": int(baseline.shape[1]),
                "augmented_feature_count": int(augmented.shape[1]),
                "positive_rate": float(y.mean()),
            },
            "notebook_features_added": added,
            "notebook_features_already_present": overlap,
            "results": {"current_456_feature_set": base_result,
                        "plus_notebook_application_features": aug_result},
            "oof_metric_delta_augmented_minus_base": delta,
            "interpretation": (
                "Incremental evidence on these development folds only. "
                "A small metric difference is not proof of robust improvement."
            ),
            "historical_aggregation_reconciliation": {
                "notebook_issue": (
                    "Notebook source groups POS_CASH_balance, credit_card_balance and "
                    "installments_payments directly by SK_ID_CURR."
                ),
                "audited_schema": (
                    "Those child tables are keyed by SK_ID_PREV and must be attributed "
                    "through previous_application before applicant aggregation."
                ),
                "bureau_balance": (
                    "Notebook correctly aggregates to SK_ID_BUREAU, joins bureau, "
                    "then aggregates to SK_ID_CURR."
                ),
                "repository_feature_builder": (
                    "scripts/feature_engineering.py already maps all three previous-loan "
                    "child tables through previous_application and maps bureau_balance "
                    "through bureau before applicant aggregation."
                ),
                "decision": (
                    "Do not reuse the notebook's saved child-table aggregates or shapes. "
                    "Use the audited repository pipeline outputs."
                ),
            },
        }
        report_path = root / "notebook_feature_comparison.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        predictions = pd.DataFrame({
            "SK_ID_CURR": ids, "TARGET": y,
            "baseline_oof_probability": base_oof,
            "augmented_oof_probability": aug_oof,
        })
        predictions_path = root / "notebook_feature_comparison_oof.parquet"
        predictions.to_parquet(predictions_path, index=False, compression="zstd")

        for path in (report_path, predictions_path):
            key = f"phase2/feature_comparison/runs/{run_id}/{path.name}"
            s3.upload_file(str(path), BUCKET, key)
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 upload verification failed: {key}")
            print("FEATURE_COMPARISON_R2_OK", key)
        s3.upload_file(str(report_path), BUCKET,
                       "phase2/feature_comparison/latest/notebook_feature_comparison.json",
                       ExtraArgs={"ContentType": "application/json"})
        print("FEATURE_COMPARISON_SUCCESS", run_id)
        print("FEATURE_COMPARISON_DELTA", json.dumps(delta, sort_keys=True))


if __name__ == "__main__":
    main()
