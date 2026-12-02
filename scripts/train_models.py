"""Leakage-safe Home Credit model benchmark and R2 artifact publisher."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
TEST_KEY = "features/latest/features_test.parquet"
SEED = 42


def client():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_pack(y, probability, threshold):
    prediction = (probability >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def best_f1_threshold(y, probability):
    thresholds = np.unique(np.quantile(probability, np.linspace(0.02, 0.98, 97)))
    scored = [(f1_score(y, probability >= t, zero_division=0), float(t)) for t in thresholds]
    return max(scored, key=lambda item: (item[0], item[1]))[1]


def main():
    s3 = client()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="home-credit-model-") as temp:
        root = Path(temp)
        train_path, test_path = root / "train.parquet", root / "test.parquet"
        for key, path in ((TRAIN_KEY, train_path), (TEST_KEY, test_path)):
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))

        frame = pd.read_parquet(train_path)
        test = pd.read_parquet(test_path)
        if "TARGET" not in frame or "TARGET" in test:
            raise ValueError("TARGET must exist in train and must be absent from test.")
        if frame["SK_ID_CURR"].duplicated().any() or test["SK_ID_CURR"].duplicated().any():
            raise ValueError("Customer IDs must be unique.")
        if set(frame["SK_ID_CURR"]) & set(test["SK_ID_CURR"]):
            raise ValueError("Train/test customer IDs overlap.")
        y = frame.pop("TARGET").astype("int8")
        train_ids = frame.pop("SK_ID_CURR").astype("int64")
        test_ids = test.pop("SK_ID_CURR").astype("int64")
        if list(frame.columns) != list(test.columns):
            raise ValueError("Train and test feature columns are not identically aligned.")

        # Remove constant/all-null fields using training data only.
        nunique = frame.nunique(dropna=False)
        kept = nunique[nunique > 1].index.tolist()
        dropped = sorted(set(frame.columns) - set(kept))
        frame, test = frame[kept], test[kept]
        numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
        categorical = [c for c in frame.columns if c not in numeric]
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler(with_mean=False)),
        ])
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=50, sparse_output=True,
                                     dtype=np.float32)),
        ])
        preprocess = ColumnTransformer([
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ], remainder="drop", sparse_threshold=1.0)

        X_train, X_valid, y_train, y_valid = train_test_split(
            frame, y, test_size=0.20, random_state=SEED, stratify=y
        )
        models = {
            "logistic_regression": Pipeline([
                ("preprocess", preprocess),
                ("model", LogisticRegression(
                    max_iter=400, class_weight="balanced", solver="saga",
                    C=0.5, random_state=SEED, n_jobs=-1,
                )),
            ]),
            "lightgbm": Pipeline([
                ("preprocess", preprocess),
                ("model", LGBMClassifier(
                    objective="binary", n_estimators=650, learning_rate=0.035,
                    num_leaves=31, max_depth=-1, min_child_samples=100,
                    subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                    class_weight="balanced", random_state=SEED, n_jobs=2,
                    verbosity=-1,
                )),
            ]),
        }
        results, probabilities = {}, {}
        for name, pipeline in models.items():
            pipeline.fit(X_train, y_train)
            prob = pipeline.predict_proba(X_valid)[:, 1]
            threshold = best_f1_threshold(y_valid.to_numpy(), prob)
            results[name] = metric_pack(y_valid.to_numpy(), prob, threshold)
            probabilities[name] = prob
            print(f"VALIDATION {name}: " + json.dumps(results[name], sort_keys=True))

        winner = max(results, key=lambda name: (results[name]["pr_auc"], results[name]["roc_auc"]))
        selected = models[winner]
        # Refit selected pipeline on the complete labelled development set after model selection.
        selected.fit(frame, y)
        threshold = results[winner]["threshold"]
        test_probability = selected.predict_proba(test)[:, 1]
        scoring = pd.DataFrame({
            "SK_ID_CURR": test_ids,
            "probability_of_default": test_probability,
            "risk_tier": pd.cut(test_probability, [-np.inf, 0.05, 0.15, 0.30, np.inf],
                                labels=["Low", "Moderate", "High", "Very high"]).astype(str),
        })
        scoring_path = root / "test_risk_scores.parquet"
        scoring.to_parquet(scoring_path, index=False, compression="zstd")

        model_path = root / "model.joblib"
        joblib.dump(selected, model_path, compress=3)
        # Gain-based importance is a global diagnostic, not a causal explanation.
        importance = []
        model_obj = selected.named_steps["model"]
        if hasattr(model_obj, "feature_importances_"):
            names = selected.named_steps["preprocess"].get_feature_names_out()
            pairs = sorted(zip(names, model_obj.feature_importances_), key=lambda x: x[1], reverse=True)[:100]
            importance = [{"feature": str(name), "gain_or_split_importance": float(value)}
                          for name, value in pairs]
        report = {
            "project": "Home Credit Risk Intelligence",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": {"train_rows": int(len(frame)), "test_rows": int(len(test)),
                        "raw_features": int(len(kept)), "numeric_features": len(numeric),
                        "categorical_features": len(categorical), "dropped_constant_features": dropped},
            "split": {"method": "stratified random holdout", "validation_fraction": 0.20,
                      "random_state": SEED, "positive_rate": float(y.mean())},
            "preprocessing": [
                "All imputers, scalers and one-hot encoders are fitted on training folds only.",
                "Numeric missingness indicators are retained.",
                "Numeric values use median imputation and sparse-compatible scaling.",
                "Categorical values use most-frequent imputation and one-hot encoding with infrequent-level grouping.",
                "Unknown validation/test categories are handled without refitting the encoder.",
                "Constant/all-null features are removed based only on the labelled development data.",
            ],
            "models": results,
            "selection": {"primary_metric": "PR-AUC", "secondary_metric": "ROC-AUC",
                          "selected_model": winner, "decision_threshold": threshold,
                          "threshold_selection": "maximum validation F1 across a validation-only threshold grid"},
            "validation_limitations": [
                "The Kaggle test set has no labels; no test performance metric is claimed.",
                "The selected pipeline is refitted on all labelled training rows after validation model selection.",
                "The validation split is a single stratified holdout; repeated CV and temporal validation are future robustness checks.",
                "The threshold is a statistical operating point, not a lender-approved credit policy.",
                "Feature importance is predictive association, not causation or a regulatory adverse-action reason code.",
            ],
            "feature_importance": importance,
            "artifacts": {},
        }
        report_path = root / "model_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        manifest = {}
        for local, key, content_type in (
            (model_path, f"models/runs/{run_id}/model.joblib", "application/octet-stream"),
            (scoring_path, f"predictions/runs/{run_id}/test_risk_scores.parquet", "application/vnd.apache.parquet"),
            (report_path, f"models/runs/{run_id}/model_report.json", "application/json"),
        ):
            s3.upload_file(str(local), BUCKET, key, ExtraArgs={"ContentType": content_type})
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if int(head["ContentLength"]) != local.stat().st_size:
                raise RuntimeError(f"R2 artifact size verification failed: {key}")
            manifest[key] = {"size_bytes": local.stat().st_size, "sha256": sha256(local)}
        report["artifacts"] = manifest
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        latest_report = root / "model_report_latest.json"
        latest_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for local, key in (
            (model_path, "models/latest/model.joblib"),
            (scoring_path, "predictions/latest/test_risk_scores.parquet"),
            (latest_report, "models/latest/model_report.json"),
        ):
            s3.upload_file(str(local), BUCKET, key)
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if int(head["ContentLength"]) != local.stat().st_size:
                raise RuntimeError(f"R2 latest artifact verification failed: {key}")
        print(f"MODEL TRAINING SUCCESS: selected={winner}, validation_pr_auc={results[winner]['pr_auc']:.6f}, validation_roc_auc={results[winner]['roc_auc']:.6f}")
        print("R2 MODEL, REPORT AND UNLABELLED TEST SCORES VERIFIED.")


if __name__ == "__main__":
    main()
