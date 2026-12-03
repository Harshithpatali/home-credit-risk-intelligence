"""Leakage-safe LightGBM experiments for Home Credit.

Protocol:
- 20% final labelled holdout is sealed before experimentation.
- Remaining 80% is split into model-development and calibration/threshold sets.
- Repeated stratified CV compares imbalance strategies and feature-quality policies.
- Calibration and operating threshold use only the calibration partition.
- Final holdout is evaluated once after selecting settings/calibration.
- No neural network, no Kaggle-test labels, no raw-data mutations.
"""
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
TEST_KEY = "features/latest/features_test.parquet"
SEED = 42
MODEL_CONFIGS = {
    "unweighted": {"class_weight": None},
    "balanced": {"class_weight": "balanced"},
}
FEATURE_POLICIES = ("baseline", "drop_very_high_missing", "drop_low_information")
N_SPLITS = 3


def get_s3():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quality_columns(x: pd.DataFrame, policy: str) -> list[str]:
    """Data-derived filtering only; caller passes a training partition."""
    if policy == "baseline":
        return list(x.columns)
    null_rate = x.isna().mean()
    nunique = x.nunique(dropna=False)
    constant = nunique <= 1
    if policy == "drop_very_high_missing":
        # 99.5% is a pre-registered diagnostic cut, not a universal rule.
        remove = constant | (null_rate >= 0.995)
    elif policy == "drop_low_information":
        # Keep missingness-aware features; remove constants and extremely sparse
        # non-null fields only when both coverage and variation are negligible.
        remove = constant | ((null_rate >= 0.98) & (nunique <= 3))
    else:
        raise ValueError(f"Unknown feature policy: {policy}")
    return [column for column in x.columns if not bool(remove[column])]


def build_pipeline(x_train: pd.DataFrame, class_weight, seed: int):
    numeric = x_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in x_train.columns if column not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=50,
            sparse_output=True, dtype=np.float32,
        )),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], remainder="drop", sparse_threshold=1.0)
    model = LGBMClassifier(
        objective="binary", n_estimators=650, learning_rate=0.035,
        num_leaves=31, max_depth=-1, min_child_samples=100,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_alpha=0.0, reg_lambda=2.0, class_weight=class_weight,
        random_state=seed, n_jobs=2, verbosity=-1,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def probability_metrics(y, p):
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1-1e-7))),
    }


def operational_metrics(y, p, threshold):
    pred = (p >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        **probability_metrics(y, p),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def choose_threshold(y, p):
    # Threshold is selected on a calibration-only set; not on CV or final holdout.
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 199)))
    scores = [(f1_score(y, p >= t, zero_division=0), float(t)) for t in grid]
    return max(scores, key=lambda item: (item[0], item[1]))[1]


def aggregate_cv(scores):
    metrics = ("pr_auc", "roc_auc", "brier", "log_loss")
    result = {}
    for metric in metrics:
        values = np.asarray([row[metric] for row in scores], dtype=float)
        result[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    result["folds"] = len(scores)
    return result


def main():
    s3 = get_s3()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-lightgbm-experiments-") as tmp:
        root = Path(tmp)
        train_path, test_path = root / "train.parquet", root / "test.parquet"
        for key, path in ((TRAIN_KEY, train_path), (TEST_KEY, test_path)):
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))
        data = pd.read_parquet(train_path)
        test = pd.read_parquet(test_path)
        if "TARGET" not in data or "TARGET" in test:
            raise ValueError("TARGET must exist only in labelled train data.")
        if (data["SK_ID_CURR"].isna().any() or test["SK_ID_CURR"].isna().any()
                or data["SK_ID_CURR"].duplicated().any()
                or test["SK_ID_CURR"].duplicated().any()):
            raise ValueError("Applicant identifiers must be non-null and unique.")
        if set(data.SK_ID_CURR) & set(test.SK_ID_CURR):
            raise ValueError("Train/test applicant IDs overlap.")
        ids = data.pop("SK_ID_CURR").astype("int64")
        test_ids = test.pop("SK_ID_CURR").astype("int64")
        y = data.pop("TARGET").astype("int8")
        if list(data.columns) != list(test.columns):
            raise ValueError("Train/test feature schemas differ.")
        if set(y.unique()) != {0, 1}:
            raise ValueError("TARGET must contain both binary classes.")

        # Seal the final holdout before feature filtering, model selection, calibration.
        dev_cal_x, holdout_x, dev_cal_y, holdout_y = train_test_split(
            data, y, test_size=0.20, random_state=SEED, stratify=y
        )
        dev_x, cal_x, dev_y, cal_y = train_test_split(
            dev_cal_x, dev_cal_y, test_size=0.20, random_state=SEED + 1,
            stratify=dev_cal_y,
        )
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + 2)

        experiments = []
        for policy in FEATURE_POLICIES:
            for strategy, settings in MODEL_CONFIGS.items():
                fold_results = []
                for fold, (tr_idx, va_idx) in enumerate(cv.split(dev_x, dev_y), start=1):
                    x_tr = dev_x.iloc[tr_idx]
                    x_va = dev_x.iloc[va_idx]
                    y_tr = dev_y.iloc[tr_idx]
                    y_va = dev_y.iloc[va_idx]
                    selected_cols = quality_columns(x_tr, policy)
                    if not selected_cols:
                        raise RuntimeError(f"Feature policy {policy} removed every feature.")
                    model = build_pipeline(x_tr[selected_cols], settings["class_weight"], SEED + fold)
                    model.fit(x_tr[selected_cols], y_tr)
                    p = model.predict_proba(x_va[selected_cols])[:, 1]
                    scores = probability_metrics(y_va, p)
                    scores.update({"fold": fold, "features_before": int(x_tr.shape[1]),
                                   "features_after": int(len(selected_cols))})
                    fold_results.append(scores)
                experiments.append({
                    "feature_policy": policy,
                    "imbalance_strategy": strategy,
                    "cv": aggregate_cv(fold_results),
                    "fold_results": fold_results,
                })
                print("CV_EXPERIMENT", json.dumps(experiments[-1], sort_keys=True))

        # Select by mean PR-AUC, then Brier as probability-quality tie breaker.
        selected_exp = max(
            experiments,
            key=lambda item: (item["cv"]["pr_auc"]["mean"], -item["cv"]["brier"]["mean"]),
        )
        policy = selected_exp["feature_policy"]
        strategy = selected_exp["imbalance_strategy"]
        class_weight = MODEL_CONFIGS[strategy]["class_weight"]
        selected_cols = quality_columns(dev_x, policy)
        base_calibrator = build_pipeline(dev_x[selected_cols], class_weight, SEED + 10)
        base_calibrator.fit(dev_x[selected_cols], dev_y)

        # Fit sigmoid calibration on the dedicated calibration partition.
        raw_cal = base_calibrator.predict_proba(cal_x[selected_cols])[:, 1]
        raw_threshold = choose_threshold(cal_y.to_numpy(), raw_cal)
        raw_cal_brier = float(brier_score_loss(cal_y, raw_cal))
        raw_cal_ece = float(np.mean([
            abs(float(np.mean(cal_y.to_numpy()[mask])) - float(np.mean(raw_cal[mask])))
            for mask in np.array_split(np.argsort(raw_cal), 10)
            if len(mask)
        ]))
        # sklearn 1.9 removed the legacy cv="prefit" option; use the public
        # FrozenEstimator API so calibration data never refits the base model.
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(
            estimator=FrozenEstimator(base_calibrator), method="sigmoid"
        )
        calibrated.fit(cal_x[selected_cols], cal_y)
        calibrated_cal = calibrated.predict_proba(cal_x[selected_cols])[:, 1]
        calibrated_threshold = choose_threshold(cal_y.to_numpy(), calibrated_cal)

        # One final evaluation of the frozen model/calibrator on untouched holdout.
        # Each probability scale uses its own threshold selected on the calibration set.
        raw_holdout = base_calibrator.predict_proba(holdout_x[selected_cols])[:, 1]
        calibrated_holdout = calibrated.predict_proba(holdout_x[selected_cols])[:, 1]
        raw_holdout_metrics = operational_metrics(
            holdout_y.to_numpy(), raw_holdout, raw_threshold
        )
        calibrated_holdout_metrics = operational_metrics(
            holdout_y.to_numpy(), calibrated_holdout, calibrated_threshold
        )

        # Keep the base model frozen after fitting the calibrator. The test scorer
        # is the same calibrated estimator evaluated on the holdout; retraining the
        # base model here would invalidate the fitted sigmoid calibration.
        test_probability = calibrated.predict_proba(test[selected_cols])[:, 1]
        scoring = pd.DataFrame({
            "SK_ID_CURR": test_ids,
            "probability_of_payment_difficulties": test_probability,
            "risk_tier": pd.cut(test_probability, [-np.inf, 0.05, 0.15, 0.30, np.inf],
                                labels=["Low", "Moderate", "High", "Very high"]).astype(str),
        })
        scoring_path = root / "test_risk_scores.parquet"
        scoring.to_parquet(scoring_path, index=False, compression="zstd")
        model_path = root / "calibrated_model.joblib"
        joblib.dump(calibrated, model_path, compress=3)

        report = {
            "project": "Home Credit Risk Intelligence",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": {
                "final_holdout_fraction": 0.20,
                "calibration_fraction_of_development_pool": 0.20,
                "development_cv": "3-fold stratified; seed=44",
                "selection_metric": "mean CV PR-AUC; Brier tie-breaker",
                "calibration": "sigmoid/Platt scaling fitted on dedicated calibration partition",
                "threshold": (
                    "Maximum F1 on the dedicated calibration partition, selected "
                    "separately for raw and calibrated probability scales"
                ),
                "holdout_touched_once_after_freeze": True,
            },
            "data": {
                "labelled_rows": int(len(y)), "test_rows": int(len(test)),
                "positive_rate": float(y.mean()), "feature_count": int(data.shape[1]),
                "selected_feature_count": int(len(selected_cols)),
            },
            "experiment_results": experiments,
            "selection": {"feature_policy": policy, "imbalance_strategy": strategy},
            "calibration_set": {
                "raw_brier": raw_cal_brier,
                "raw_ece_10_equal_frequency_bins": raw_cal_ece,
                "calibrated_brier": float(brier_score_loss(cal_y, calibrated_cal)),
                "calibrated_log_loss": float(log_loss(cal_y, np.clip(calibrated_cal,1e-7,1-1e-7))),
                "raw_operating_threshold": float(raw_threshold),
                "calibrated_operating_threshold": float(calibrated_threshold),
                "calibration_fit_metrics_note": (
                    "Metrics on the calibration partition are calibration-fit diagnostics, "
                    "not an independent estimate of calibration generalization."
                ),
            },
            "untouched_holdout": {
                "raw_probability_metrics": probability_metrics(holdout_y, raw_holdout),
                "raw_operating_metrics": raw_holdout_metrics,
                "calibrated_probability_metrics": probability_metrics(holdout_y, calibrated_holdout),
                "calibrated_operating_metrics": calibrated_holdout_metrics,
            },
            "model": {"family": "LightGBM only", "n_estimators": 650, "learning_rate": 0.035,
                      "num_leaves": 31, "min_child_samples": 100, "subsample": 0.85,
                      "subsample_freq": 1, "colsample_bytree": 0.85,
                      "reg_alpha": 0.0, "reg_lambda": 2.0},
            "limitations": [
                "CV model-selection folds are not used to tune the operating threshold.",
                "Calibration is fitted on a separate partition; final holdout remains untouched until final evaluation.",
                "The test set is unlabelled and used only for scoring.",
                "Threshold is an analytical operating point, not an approved credit policy.",
                "Sigmoid calibration is fitted to a fixed fitted base model; further external validation is needed before operational use.",
            ],
        }
        report_path = root / "lightgbm_experiment_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        manifest = {}
        for local, key, ctype in (
            (model_path, f"models/experiments/{run_id}/calibrated_model.joblib", "application/octet-stream"),
            (scoring_path, f"predictions/experiments/{run_id}/test_risk_scores.parquet", "application/vnd.apache.parquet"),
            (report_path, f"models/experiments/{run_id}/lightgbm_experiment_report.json", "application/json"),
        ):
            s3.upload_file(str(local), BUCKET, key, ExtraArgs={"ContentType": ctype})
            head = s3.head_object(Bucket=BUCKET, Key=key)
            manifest[key] = {"size_bytes": local.stat().st_size, "sha256": sha256(local)}
            if int(head["ContentLength"]) != local.stat().st_size:
                raise RuntimeError(f"R2 artifact size verification failed for {key}")
        report["artifacts"] = manifest
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        latest_report = root / "lightgbm_experiment_report_latest.json"
        latest_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for local, key in (
            (model_path, "models/experiments/latest/calibrated_model.joblib"),
            (scoring_path, "predictions/experiments/latest/test_risk_scores.parquet"),
            (latest_report, "models/experiments/latest/lightgbm_experiment_report.json"),
        ):
            s3.upload_file(str(local), BUCKET, key)
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if int(head["ContentLength"]) != local.stat().st_size:
                raise RuntimeError(f"R2 latest artifact verification failed for {key}")
        print("LIGHTGBM_EXPERIMENT_SUCCESS", run_id)
        print("SELECTED", json.dumps(report["selection"], sort_keys=True))
        print("CALIBRATION", json.dumps(report["calibration_set"], sort_keys=True))
        print("FINAL_HOLDOUT", json.dumps(report["untouched_holdout"], sort_keys=True))


if __name__ == "__main__":
    main()
