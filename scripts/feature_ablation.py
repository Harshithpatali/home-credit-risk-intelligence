"""Controlled application-only versus full-feature Home Credit ablation.

Uses the same stratified holdout, preprocessing policy and LightGBM parameters
for both experiments. Results are validation-only and are written to a new R2
experiments/ prefix; the existing production/demo model artifacts are untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
SEED = 42
HISTORY_PREFIXES = (
    "bureau_", "previous_", "credit_card_", "installments_",
    "pos_cash_", "bureau_balance_",
)


def make_client():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def make_pipeline(frame: pd.DataFrame) -> Pipeline:
    numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [col for col in frame.columns if col not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler(with_mean=False)),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=50,
                sparse_output=True, dtype=np.float32,
            )),
        ]), categorical))
    preprocess = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    model = LGBMClassifier(
        objective="binary", n_estimators=650, learning_rate=0.035,
        num_leaves=31, max_depth=-1, min_child_samples=100,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
        class_weight="balanced", random_state=SEED, n_jobs=2, verbosity=-1,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def select_f1_threshold(y: np.ndarray, probability: np.ndarray) -> float:
    thresholds = np.unique(np.quantile(probability, np.linspace(0.02, 0.98, 97)))
    return float(max(
        ((f1_score(y, probability >= threshold, zero_division=0), float(threshold))
         for threshold in thresholds),
        key=lambda item: (item[0], item[1]),
    )[1])


def evaluate(name: str, columns: list[str], frame: pd.DataFrame,
             y_train: pd.Series, y_valid: pd.Series) -> dict:
    started = time.perf_counter()
    pipeline = make_pipeline(frame.loc[y_train.index, columns])
    pipeline.fit(frame.loc[y_train.index, columns], y_train)
    probability = pipeline.predict_proba(frame.loc[y_valid.index, columns])[:, 1]
    threshold = select_f1_threshold(y_valid.to_numpy(), probability)
    prediction = probability >= threshold
    return {
        "experiment": name,
        "feature_count": len(columns),
        "numeric_feature_count": len(frame[columns].select_dtypes(include=["number", "bool"]).columns),
        "categorical_feature_count": len(columns) - len(frame[columns].select_dtypes(include=["number", "bool"]).columns),
        "pr_auc": float(average_precision_score(y_valid, probability)),
        "roc_auc": float(roc_auc_score(y_valid, probability)),
        "brier_score": float(brier_score_loss(y_valid, probability)),
        "threshold_max_f1": threshold,
        "precision_at_threshold": float(precision_score(y_valid, prediction, zero_division=0)),
        "recall_at_threshold": float(recall_score(y_valid, prediction, zero_division=0)),
        "f1_at_threshold": float(f1_score(y_valid, prediction, zero_division=0)),
        "fit_and_validation_seconds": round(time.perf_counter() - started, 2),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    s3 = make_client()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="home-credit-ablation-") as temp:
        local = Path(temp) / "features_train.parquet"
        s3.head_object(Bucket=BUCKET, Key=TRAIN_KEY)
        s3.download_file(BUCKET, TRAIN_KEY, str(local))
        data = pd.read_parquet(local)
        if "TARGET" not in data or "SK_ID_CURR" not in data:
            raise ValueError("Training features must contain TARGET and SK_ID_CURR.")
        if data["SK_ID_CURR"].duplicated().any():
            raise ValueError("Duplicate customer IDs found.")
        y = data.pop("TARGET").astype("int8")
        data = data.drop(columns=["SK_ID_CURR"])
        data = data.replace([np.inf, -np.inf], np.nan)

        history_columns = [
            col for col in data.columns
            if col.startswith(HISTORY_PREFIXES)
        ]
        application_columns = [col for col in data.columns if col not in history_columns]
        if not application_columns or not history_columns:
            raise RuntimeError(
                f"Could not separate feature families: application={len(application_columns)}, "
                f"history={len(history_columns)}"
            )
        X_train_idx, X_valid_idx = train_test_split(
            np.arange(len(data)), test_size=0.20, random_state=SEED, stratify=y
        )
        y_train, y_valid = y.iloc[X_train_idx], y.iloc[X_valid_idx]
        # Keep the same row indexes as y so evaluate() selects the exact split.
        data.index = np.arange(len(data))
        y_train.index = X_train_idx
        y_valid.index = X_valid_idx

        results = [
            evaluate("application_only", application_columns, data, y_train, y_valid),
            evaluate("full_application_plus_history", list(data.columns), data, y_train, y_valid),
        ]
        by_name = {item["experiment"]: item for item in results}
        app, full = by_name["application_only"], by_name["full_application_plus_history"]
        report = {
            "project": "Home Credit Risk Intelligence",
            "experiment": "application-only versus full aggregated feature set",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "training_rows": int(len(data)),
                "positive_rate": float(y.mean()),
                "application_feature_count": len(application_columns),
                "history_feature_count": len(history_columns),
                "history_feature_families": {
                    prefix.rstrip("_"): sum(col.startswith(prefix) for col in history_columns)
                    for prefix in HISTORY_PREFIXES
                },
            },
            "validation": {
                "method": "same stratified random 80/20 holdout as initial benchmark",
                "random_state": SEED,
                "positive_rate": float(y_valid.mean()),
                "random_ranking_pr_auc_reference": float(y_valid.mean()),
            },
            "controls": [
                "Both experiments use identical row split, LightGBM hyperparameters and preprocessing.",
                "All imputers, scalers and encoders are fitted on the development-training partition only.",
                "Threshold is selected independently on validation to maximize F1; PR-AUC and ROC-AUC are threshold-independent.",
                "No Kaggle test labels are used.",
                "This is a feature-family ablation, not hyperparameter tuning or final model selection.",
            ],
            "results": results,
            "delta_full_minus_application_only": {
                metric: float(full[metric] - app[metric])
                for metric in ("pr_auc", "roc_auc", "brier_score", "precision_at_threshold",
                               "recall_at_threshold", "f1_at_threshold")
            },
            "interpretation": (
                "Positive PR-AUC/ROC-AUC deltas indicate the aggregated history features improve "
                "ranking on this holdout. Negative deltas suggest the current aggregation may add "
                "noise or require feature-quality work. Confirm with repeated validation before "
                "making a final feature decision."
            ),
            "artifacts": {},
        }
        report_path = Path(temp) / "feature_ablation_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        keys = (
            (f"experiments/feature-ablation/runs/{run_id}/feature_ablation_report.json",
             "application/json"),
            ("experiments/feature-ablation/latest/feature_ablation_report.json",
             "application/json"),
        )
        verified = []
        for key, content_type in keys:
            s3.upload_file(str(report_path), BUCKET, key, ExtraArgs={"ContentType": content_type})
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if int(head["ContentLength"]) != report_path.stat().st_size:
                raise RuntimeError(f"R2 artifact size verification failed: {key}")
            verified.append(key)
        report["artifacts"] = {
            "uploaded_and_size_verified": verified,
            "sha256": sha256(report_path),
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        # Upload the final report; its own hash is intentionally not embedded in itself.
        for key, content_type in keys:
            s3.upload_file(str(report_path), BUCKET, key, ExtraArgs={"ContentType": content_type})
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if int(head["ContentLength"]) != report_path.stat().st_size:
                raise RuntimeError(f"R2 final report verification failed: {key}")
        for item in results:
            print("ABLATION RESULT: " + json.dumps(item, sort_keys=True))
        print("ABLATION DELTA: " + json.dumps(report["delta_full_minus_application_only"], sort_keys=True))
        print("FEATURE ABLATION SUCCESS: versioned and latest reports verified in private R2.")


if __name__ == "__main__":
    main()
