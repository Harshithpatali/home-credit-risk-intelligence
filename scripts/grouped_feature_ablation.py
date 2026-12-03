"""Repeated grouped feature ablations for Home Credit.

Runs three-fold stratified CV for the full feature set, application-only,
and leave-one-history-family-out variants. Results are isolated under
experiments/grouped-ablation and never overwrite benchmark model artifacts.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
SEED = 42
FAMILIES = {
    "bureau": ("bureau_", "bureau_balance_"),
    "previous_application": ("previous_",),
    "credit_card": ("credit_card_",),
    "installments": ("installments_",),
    "pos_cash": ("pos_cash_",),
}


def s3_client():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing R2 environment variables: {missing}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def make_pipeline(x: pd.DataFrame) -> Pipeline:
    numeric = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in x.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler(with_mean=False)),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=50, sparse_output=True,
                                     dtype=np.float32)),
        ]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    model = LGBMClassifier(
        objective="binary", n_estimators=650, learning_rate=0.035,
        num_leaves=31, max_depth=-1, min_child_samples=100,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
        class_weight="balanced", random_state=SEED, n_jobs=2, verbosity=-1,
    )
    return Pipeline([("prep", prep), ("model", model)])


def main():
    s3 = s3_client()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-group-ablation-") as tmp:
        path = Path(tmp) / "train.parquet"
        s3.head_object(Bucket=BUCKET, Key=TRAIN_KEY)
        s3.download_file(BUCKET, TRAIN_KEY, str(path))
        frame = pd.read_parquet(path)
        if "TARGET" not in frame or "SK_ID_CURR" not in frame:
            raise ValueError("Training parquet must contain TARGET and SK_ID_CURR.")
        if frame.SK_ID_CURR.duplicated().any():
            raise ValueError("Duplicate SK_ID_CURR values.")
        y = frame.pop("TARGET").astype("int8")
        frame = frame.drop(columns=["SK_ID_CURR"]).replace([np.inf, -np.inf], np.nan)
        all_cols = list(frame.columns)
        family_cols = {
            family: [c for c in all_cols if c.startswith(prefixes)]
            for family, prefixes in FAMILIES.items()
        }
        history = set(c for cols in family_cols.values() for c in cols)
        app_cols = [c for c in all_cols if c not in history]
        if not app_cols or any(not cols for cols in family_cols.values()):
            raise RuntimeError(f"Unexpected feature-family mapping: app={len(app_cols)}, groups={ {k:len(v) for k,v in family_cols.items()} }")

        variants = {"full": all_cols, "application_only": app_cols}
        for family, cols in family_cols.items():
            removed = set(cols)
            variants[f"without_{family}"] = [c for c in all_cols if c not in removed]

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        rows = []
        started_all = time.perf_counter()
        for variant, columns in variants.items():
            for fold, (tr, va) in enumerate(cv.split(frame, y), start=1):
                start = time.perf_counter()
                model = make_pipeline(frame.iloc[tr][columns])
                model.fit(frame.iloc[tr][columns], y.iloc[tr])
                p = model.predict_proba(frame.iloc[va][columns])[:, 1]
                rows.append({
                    "variant": variant, "fold": fold,
                    "feature_count": len(columns),
                    "pr_auc": float(average_precision_score(y.iloc[va], p)),
                    "roc_auc": float(roc_auc_score(y.iloc[va], p)),
                    "brier_score": float(brier_score_loss(y.iloc[va], p)),
                    "fit_seconds": round(time.perf_counter() - start, 2),
                })
                print("GROUP_ABLATION_FOLD: " + json.dumps(rows[-1], sort_keys=True), flush=True)

        results = []
        for variant in variants:
            fold_rows = [r for r in rows if r["variant"] == variant]
            summary = {"variant": variant, "feature_count": len(variants[variant]), "folds": len(fold_rows)}
            for metric in ("pr_auc", "roc_auc", "brier_score", "fit_seconds"):
                values = np.asarray([r[metric] for r in fold_rows], dtype=float)
                summary[f"{metric}_mean"] = float(values.mean())
                summary[f"{metric}_std"] = float(values.std(ddof=1))
            results.append(summary)
        full_pr = next(r["pr_auc_mean"] for r in results if r["variant"] == "full")
        for r in results:
            r["pr_auc_delta_vs_full"] = float(r["pr_auc_mean"] - full_pr)
        report = {
            "project": "Home Credit Risk Intelligence",
            "experiment": "repeated grouped history-family ablation",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": {"rows": len(frame), "positive_rate": float(y.mean()),
                        "application_features": len(app_cols),
                        "history_features_by_family": {k: len(v) for k, v in family_cols.items()}},
            "validation": {"method": "3-fold stratified cross-validation",
                           "random_state": SEED, "folds": 3},
            "model": {"type": "LightGBM", "n_estimators": 650, "learning_rate": 0.035,
                      "num_leaves": 31, "min_child_samples": 100,
                      "class_weight": "balanced"},
            "interpretation": "without_<family> measures the change when that family is removed. A negative PR-AUC delta versus full means removal hurt performance, suggesting the family contributes useful signal. Compare fold variability before conclusions.",
            "fold_results": rows,
            "summary": results,
            "total_runtime_seconds": round(time.perf_counter() - started_all, 2),
            "artifacts": {},
        }
        out = Path(tmp) / "grouped_ablation.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        keys = [f"experiments/grouped-ablation/runs/{run_id}/grouped_ablation.json",
                "experiments/grouped-ablation/latest/grouped_ablation.json"]
        for key in keys:
            s3.upload_file(str(out), BUCKET, key, ExtraArgs={"ContentType": "application/json"})
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != out.stat().st_size:
                raise RuntimeError(f"R2 verification failed: {key}")
        print("GROUP_ABLATION_SUMMARY: " + json.dumps(results, sort_keys=True), flush=True)
        print(f"GROUP_ABLATION_SUCCESS: {keys}", flush=True)


if __name__ == "__main__":
    main()
