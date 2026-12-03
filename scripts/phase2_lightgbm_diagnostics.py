"""Phase 2 LightGBM diagnostics and controlled optimization.

The original labelled holdout was already inspected in Phase 1 model selection.
This workflow therefore does not reuse it. All diagnostics and selection here
use stratified out-of-fold predictions across the labelled training population.
The Kaggle test set is used only for scoring.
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
SEED = 20261203
PHASE1_HOLDOUT_SEED = 42
N_SPLITS = 3
BASE_PARAMS = {
    "objective": "binary", "n_estimators": 650, "learning_rate": 0.035,
    "num_leaves": 31, "max_depth": -1, "min_child_samples": 100,
    "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.85,
    "reg_alpha": 0.0, "reg_lambda": 2.0, "class_weight": None,
}
CONFIGS = {
    "baseline_reproduction": {},
    "regularized": {"num_leaves": 15, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0},
    "shallow_trees": {"num_leaves": 31, "max_depth": 7,
                      "min_child_samples": 150, "reg_alpha": 0.1,
                      "reg_lambda": 5.0},
    "higher_capacity": {"num_leaves": 63, "min_child_samples": 150,
                        "reg_alpha": 0.1, "reg_lambda": 5.0},
    "balanced_class_weight": {"class_weight": "balanced"},
    "bagged_regularized": {
        "num_leaves": 31, "max_depth": 7, "min_child_samples": 200,
        "subsample": 0.70, "subsample_freq": 1, "colsample_bytree": 0.75,
        "reg_alpha": 0.25, "reg_lambda": 8.0,
    },
}


def get_s3():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pipeline(x: pd.DataFrame, overrides: dict | None = None, seed: int = SEED):
    numeric = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in x.columns if c not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=50, sparse_output=True,
                                 dtype=np.float32)),
    ])
    preprocess = ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop", sparse_threshold=1.0,
    )
    params = {**BASE_PARAMS, **(overrides or {}), "random_state": seed, "n_jobs": 2, "verbosity": -1}
    return Pipeline([("preprocess", preprocess), ("model", LGBMClassifier(**params))])


def probability_metrics(y, p):
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
    }


def phase2_development_indices(y):
    """Recreate Phase 1's 80/20 split so Phase 2 never tunes on its prior holdout."""
    indices = np.arange(len(y))
    development, prior_holdout = train_test_split(
        indices, test_size=0.20, random_state=PHASE1_HOLDOUT_SEED,
        stratify=np.asarray(y),
    )
    return np.asarray(development, dtype=np.int64), np.asarray(prior_holdout, dtype=np.int64)


def replace_infinite_values(frame: pd.DataFrame):
    """Convert numeric +/- infinity to missing for model preprocessing; preserve source artifacts."""
    result = frame.copy()
    counts = {}
    numeric_columns = result.select_dtypes(include=["number"]).columns
    for column in numeric_columns:
        values = result[column].to_numpy(dtype=np.float64, na_value=np.nan)
        count = int(np.isinf(values).sum())
        if count:
            result[column] = result[column].replace([np.inf, -np.inf], np.nan)
            counts[str(column)] = count
    return result, counts


def fold_metric_summary(fold_rows):
    summary = {}
    for metric in ("pr_auc", "roc_auc", "brier", "log_loss"):
        values = np.asarray([row[metric] for row in fold_rows], dtype=float)
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }
    return summary


def normalize_tree_shap_contributions(contributions, feature_count):
    """Return positive-class TreeSHAP values as (rows, features + bias).

    LightGBM may return a dense matrix, a scipy sparse matrix, a class-aware
    3-D array, or a list of sparse matrices (one per class). For binary
    classification, select the positive-class contribution matrix when a
    class list is returned. Convert sparse results explicitly before NumPy
    coercion: np.asarray(scipy_sparse_matrix) creates a zero-dimensional
    object array and hides the actual matrix shape.
    """
    expected = feature_count + 1

    if isinstance(contributions, (list, tuple)):
        if len(contributions) not in (1, 2):
            raise ValueError(
                f"Unsupported TreeSHAP class-list length {len(contributions)}; "
                "expected one binary output or two class outputs."
            )
        contributions = contributions[-1]

    if hasattr(contributions, "toarray") and callable(contributions.toarray):
        contributions = contributions.toarray()

    values = np.asarray(contributions)
    if values.ndim == 3:
        if values.shape[1] == expected and values.shape[2] in (1, 2):
            values = values[:, :, -1]
        elif values.shape[2] == expected and values.shape[1] in (1, 2):
            values = values[:, -1, :]
        else:
            raise ValueError(
                f"Unsupported 3-D TreeSHAP shape {values.shape}; "
                f"expected a class axis of size 2 and contribution axis {expected}."
            )
    if values.ndim != 2 or values.shape[1] != expected:
        raise ValueError(
            f"TreeSHAP shape {values.shape} does not match "
            f"(n_rows, {expected}) for {feature_count} features."
        )
    return values


def compute_explanation_importance(booster, transformed, feature_names):
    """Compute native TreeSHAP on dense input, with an explicit gain fallback.

    Some LightGBM builds return an unsupported scalar/shape for pred_contrib on
    sparse matrices. Densify only the bounded explanation sample. If the build
    still cannot return valid SHAP values, keep the pipeline alive and use the
    separately labelled gain-importance fallback.
    """
    names=np.asarray(feature_names).astype(str)
    if names.ndim != 1 or len(names)==0:
        raise ValueError("Expected non-empty one-dimensional transformed feature names.")
    try:
        dense=transformed.toarray() if hasattr(transformed,"toarray") else transformed
        dense=np.asarray(dense,dtype=np.float64,order="C")
        if dense.ndim != 2 or dense.shape[1] != len(names):
            raise ValueError(
                f"Explanation input shape {dense.shape} does not match {len(names)} features."
            )
        raw=booster.predict(dense,pred_contrib=True)
        contributions=normalize_tree_shap_contributions(raw,feature_count=len(names))
        mean_abs=np.abs(contributions[:,:-1]).mean(axis=0)
        gain=np.asarray(booster.feature_importance(importance_type="gain"),dtype=float)
        if gain.shape != (len(names),):
            raise ValueError(f"Gain importance shape {gain.shape} does not match {(len(names),)}.")
        table=pd.DataFrame({
            "transformed_feature":names,
            "importance_method":"lightgbm_native_treeshap",
            "importance_score":mean_abs,
            "mean_absolute_shap":mean_abs,
            "gain_importance":gain,
        }).sort_values("importance_score",ascending=False)
        return table,"lightgbm_native_treeshap",None
    except Exception as exc:
        gain=np.asarray(booster.feature_importance(importance_type="gain"),dtype=float)
        if gain.shape != (len(names),):
            raise RuntimeError(
                f"TreeSHAP failed and gain fallback has shape {gain.shape}; "
                f"expected {(len(names),)}."
            ) from exc
        table=pd.DataFrame({
            "transformed_feature":names,
            "importance_method":"lightgbm_gain_fallback",
            "importance_score":gain,
            "mean_absolute_shap":np.full(len(names),np.nan,dtype=float),
            "gain_importance":gain,
        }).sort_values("importance_score",ascending=False)
        return table,"lightgbm_gain_fallback",f"{type(exc).__name__}: {exc}"


def best_f1_threshold(y, p):
    thresholds = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 199)))
    return max(
        ((float(f1_score(y, p >= t, zero_division=0)), float(t)) for t in thresholds),
        key=lambda pair: (pair[0], pair[1]),
    )[1]


def decile_table(y, p):
    frame = pd.DataFrame({"target": np.asarray(y), "probability": np.asarray(p)})
    frame["risk_decile"] = pd.qcut(frame["probability"].rank(method="first"), 10,
                                   labels=False) + 1
    result = frame.groupby("risk_decile", observed=True).agg(
        applicants=("target", "size"), positives=("target", "sum"),
        mean_predicted_probability=("probability", "mean"),
        observed_positive_rate=("target", "mean"),
    ).reset_index()
    result["lift_vs_population"] = result["observed_positive_rate"] / float(np.mean(y))
    return result


def calibration_bins(y, p, bins=10):
    frame = pd.DataFrame({"target": np.asarray(y), "probability": np.asarray(p)})
    frame["bin"] = pd.qcut(frame["probability"].rank(method="first"), bins,
                           labels=False, duplicates="drop")
    result = frame.groupby("bin", observed=True).agg(
        count=("target", "size"), mean_probability=("probability", "mean"),
        observed_rate=("target", "mean"),
    ).reset_index()
    result["absolute_gap"] = (result["mean_probability"] - result["observed_rate"]).abs()
    ece = float((result["count"] / len(frame) * result["absolute_gap"]).sum())
    return result, ece


def subgroup_table(frame, y, p, column):
    if column not in frame:
        return []
    values = frame[column].astype("string").fillna("Missing")
    rows = []
    for value, idx in values.groupby(values).groups.items():
        if len(idx) < 500:
            continue
        yy = np.asarray(y)[np.asarray(list(idx), dtype=int)]
        pp = np.asarray(p)[np.asarray(list(idx), dtype=int)]
        rows.append({
            "feature": column, "group": str(value), "n": int(len(idx)),
            "positive_rate": float(np.mean(yy)),
            "pr_auc": float(average_precision_score(yy, pp)) if len(np.unique(yy)) == 2 else None,
            "roc_auc": float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else None,
            "brier": float(brier_score_loss(yy, pp)),
        })
    return rows


def main():
    s3 = get_s3()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-phase2-") as tmp:
        root = Path(tmp)
        train_path, test_path = root / "train.parquet", root / "test.parquet"
        for key, path in ((TRAIN_KEY, train_path), (TEST_KEY, test_path)):
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))
        train = pd.read_parquet(train_path)
        test = pd.read_parquet(test_path)
        if "TARGET" not in train or "TARGET" in test:
            raise ValueError("TARGET must exist only in labelled training data.")
        if "SK_ID_CURR" not in train or "SK_ID_CURR" not in test:
            raise ValueError("SK_ID_CURR is required in train and test.")
        if (train["SK_ID_CURR"].isna().any() or test["SK_ID_CURR"].isna().any()
                or train["SK_ID_CURR"].duplicated().any()
                or test["SK_ID_CURR"].duplicated().any()):
            raise ValueError("Applicant identifiers must be non-null and unique.")
        if train["TARGET"].isna().any() or set(train["TARGET"].unique()) != {0, 1}:
            raise ValueError("TARGET must be complete and contain exactly classes 0 and 1.")
        if set(train.SK_ID_CURR) & set(test.SK_ID_CURR):
            raise ValueError("Train/test applicant IDs overlap.")
        ids = train.pop("SK_ID_CURR").astype("int64").reset_index(drop=True)
        test_ids = test.pop("SK_ID_CURR").astype("int64").reset_index(drop=True)
        y = train.pop("TARGET").astype("int8").reset_index(drop=True)
        x = train.reset_index(drop=True)
        test = test.reset_index(drop=True)
        if list(x.columns) != list(test.columns):
            raise ValueError("Train/test feature schemas differ.")
        if x.columns.duplicated().any():
            raise ValueError("Duplicate feature names are not allowed.")
        x, train_infinity_counts = replace_infinite_values(x)
        test, test_infinity_counts = replace_infinite_values(test)

        # Reconstruct the original Phase 1 holdout split (seed 42). It is excluded
        # from all Phase 2 folds and all configuration selection.
        development_idx, prior_holdout_idx = phase2_development_indices(y)
        x_dev = x.iloc[development_idx].reset_index(drop=True)
        y_dev = y.iloc[development_idx].reset_index(drop=True)
        ids_dev = ids.iloc[development_idx].reset_index(drop=True)

        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        experiment_rows = []
        oof_by_config = {}
        for name, overrides in CONFIGS.items():
            oof = np.full(len(y_dev), np.nan, dtype="float64")
            fold_rows = []
            for fold, (tr_idx, va_idx) in enumerate(cv.split(x_dev, y_dev), start=1):
                model = build_pipeline(x_dev.iloc[tr_idx], overrides, SEED + fold)
                model.fit(x_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
                probability = model.predict_proba(x_dev.iloc[va_idx])[:, 1]
                oof[va_idx] = probability
                fold_rows.append({"fold": fold, **probability_metrics(y_dev.iloc[va_idx], probability)})
                print("PHASE2_FOLD", json.dumps({
                    "configuration": name, "fold": fold, **fold_rows[-1]
                }, sort_keys=True))
            if not np.isfinite(oof).all():
                raise RuntimeError(f"Incomplete OOF predictions for {name}")
            metrics = probability_metrics(y_dev, oof)
            experiment_rows.append({
                "configuration": name, "parameters": {**BASE_PARAMS, **overrides},
                "oof_metrics": metrics, "fold_metrics": fold_rows,
                "fold_metric_summary": fold_metric_summary(fold_rows),
            })
            oof_by_config[name] = oof
            print("PHASE2_CONFIG", json.dumps(experiment_rows[-1], sort_keys=True))

        # Configuration selection and all Phase 2 OOF diagnostics use only the
        # original 80% development pool. The earlier 20% holdout is never in CV.
        selected = max(experiment_rows,
                       key=lambda row: (row["oof_metrics"]["pr_auc"],
                                        -row["oof_metrics"]["brier"]))
        selected_name = selected["configuration"]
        selected_oof = oof_by_config[selected_name]
        threshold = best_f1_threshold(y_dev, selected_oof)
        oof_pred = selected_oof >= threshold
        tn, fp, fn, tp = confusion_matrix(y_dev, oof_pred, labels=[0, 1]).ravel()

        deciles = decile_table(y_dev, selected_oof)
        calibration, ece = calibration_bins(y_dev, selected_oof)
        error_frame = pd.DataFrame({
            "SK_ID_CURR": ids_dev, "TARGET": y_dev, "oof_probability": selected_oof,
            "oof_prediction_at_0_5": (selected_oof >= 0.5).astype("int8"),
            "oof_prediction_at_f1_threshold": oof_pred.astype("int8"),
        })
        error_frame["error_type_at_f1_threshold"] = np.select(
            [(y_dev.to_numpy() == 1) & (~oof_pred),
             (y_dev.to_numpy() == 0) & oof_pred],
            ["false_negative", "false_positive"], default="correct",
        )
        errors = error_frame[error_frame.error_type_at_f1_threshold != "correct"].copy()
        errors["absolute_confidence"] = np.abs(errors.oof_probability - errors.TARGET)
        errors = errors.sort_values("absolute_confidence", ascending=False).head(5000)

        # Fit the chosen specification on all labelled rows for the scoring artifact.
        final_model = build_pipeline(x, selected["parameters"], SEED + 100)
        final_model.fit(x, y)
        test_probability = final_model.predict_proba(test)[:, 1]
        scores = pd.DataFrame({
            "SK_ID_CURR": test_ids,
            "probability_of_payment_difficulties": test_probability,
            "risk_tier": pd.cut(test_probability, [-np.inf, 0.05, 0.15, 0.30, np.inf],
                                labels=["Low", "Moderate", "High", "Very high"]).astype(str),
        })

        # Native TreeSHAP on a bounded dense sample avoids sparse pred_contrib
        # paths that can return unsupported scalar outputs in some LightGBM builds.
        # If SHAP remains unavailable, emit clearly labelled gain importance.
        sample_n = min(5000, len(x))
        sample = x.sample(n=sample_n, random_state=SEED)
        transformed = final_model.named_steps["preprocess"].transform(sample)
        booster = final_model.named_steps["model"].booster_
        feature_names = final_model.named_steps["preprocess"].get_feature_names_out()
        explanation_table, explanation_method, explanation_error = (
            compute_explanation_importance(booster, transformed, feature_names)
        )
        explanation_table = explanation_table.head(100)

        # Feature-level missingness/coverage diagnostics, not automatic deletion.
        missing = pd.DataFrame({
            "feature": x.columns.astype(str),
            "missing_rate": x.isna().mean().to_numpy(),
            "n_unique_including_missing": x.nunique(dropna=False).to_numpy(),
        }).sort_values("missing_rate", ascending=False)

        segment_rows = []
        for col in (
            "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "ORGANIZATION_TYPE",
            "CODE_GENDER", "NAME_EDUCATION_TYPE",
        ):
            segment_rows.extend(subgroup_table(x_dev, y_dev, selected_oof, col))

        # Persist diagnostics as transparent, versioned CSV/JSON artifacts.
        tables = {
            "oof_predictions": pd.DataFrame({
                "SK_ID_CURR": ids_dev, "TARGET": y_dev, "oof_probability": selected_oof
            }),
            "risk_deciles": deciles,
            "calibration_bins": calibration,
            "error_cases_top5000": errors,
            "global_feature_importance_top100": explanation_table,
            "feature_missingness": missing,
            "subgroup_metrics": pd.DataFrame(segment_rows),
            "test_risk_scores": scores,
        }
        table_meta = {}
        for name, frame in tables.items():
            path = root / f"{name}.parquet"
            frame.to_parquet(path, index=False, compression="zstd")
            table_meta[name] = {
                "file": path.name, "rows": int(len(frame)),
                "sha256": file_sha256(path), "size_bytes": int(path.stat().st_size),
            }

        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "2 — diagnostics and controlled LightGBM optimization",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "train_r2_key": TRAIN_KEY, "test_r2_key": TEST_KEY,
                "github_sha": os.getenv("GITHUB_SHA"),
            },
            "evaluation_protocol": {
                "method": "3-fold stratified OOF over the original Phase 1 development pool only",
                "phase1_holdout_split": {
                    "fraction": 0.20, "random_state": PHASE1_HOLDOUT_SEED,
                },
                "phase1_holdout_rows_in_phase2_cv": 0,
                "phase1_holdout_previously_evaluated": True,
                "phase1_holdout_is_fresh_independent_test": False,
                "holdout_note": (
                    "The original 20% Phase 1 holdout is excluded from Phase 2 folds and "
                    "configuration selection. It was already evaluated in Phase 1, so it "
                    "is not presented as a fresh independent test set."
                ),
                "selection_metric": "OOF PR-AUC; Brier score tie-breaker",
                "test_labels_used": False,
                "threshold_note": (
                    "Maximum-F1 OOF threshold is an exploratory development diagnostic "
                    "only; it is not a lending policy or unbiased operating-point estimate."
                ),
                "final_scoring_model": (
                    "After configuration selection, the scorer is refit on all labelled "
                    "rows. No holdout performance claim is made for this refit."
                ),
            },
            "data": {
                "labelled_rows": int(len(y)), "phase2_cv_rows": int(len(y_dev)),
                "phase1_holdout_rows_excluded": int(len(prior_holdout_idx)),
                "test_rows": int(len(test)), "positive_rate": float(y.mean()),
                "phase2_cv_positive_rate": float(y_dev.mean()),
                "feature_count": int(x.shape[1]),
                "train_infinite_values_converted_to_missing": int(sum(train_infinity_counts.values())),
                "test_infinite_values_converted_to_missing": int(sum(test_infinity_counts.values())),
            },
            "experiments": experiment_rows,
            "selection": {"configuration": selected_name, "parameters": selected["parameters"]},
            "selected_oof": {
                **selected["oof_metrics"], "ece_10_equal_frequency_bins": ece,
                "f1_threshold_diagnostic": threshold,
                "f1_at_diagnostic_threshold": float(f1_score(y_dev, oof_pred, zero_division=0)),
                "precision_at_diagnostic_threshold": float(precision_score(y_dev, oof_pred, zero_division=0)),
                "recall_at_diagnostic_threshold": float(recall_score(y_dev, oof_pred, zero_division=0)),
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            },
            "diagnostics": {
                "error_cases_exported": int(len(errors)),
                "phase2_oof_rows": int(len(y_dev)),
                "risk_and_calibration_tables_are_development_diagnostics": True,
                "subgroup_audit_fields": [
                    "contract_type", "income_type", "organization_type",
                    "gender", "education_type",
                ],
                "explanation_sample_rows": int(sample_n),
                "explanation_method": explanation_method,
                "explanation_fallback_reason": explanation_error,
                "importance_semantics": (
                    "Native TreeSHAP mean absolute contribution when available; otherwise "
                    "LightGBM gain importance. Gain is not SHAP."
                ),
                "subgroup_metrics": segment_rows,
                "missingness_is_diagnostic_not_a_drop_rule": True,
            },
            "artifacts": table_meta,
            "limitations": [
                "OOF metrics use the original 80% development pool and are not an independent external test.",
                "The Phase 1 holdout was evaluated previously; it is excluded from Phase 2 tuning but is not a fresh test set.",
                "The prior calibration partition is now part of the Phase 2 development pool; this is a later-stage model-development experiment.",
                "No claim of generalization to future applicants is made.",
                "The Kaggle test set is unlabelled and is used only for risk scoring.",
                "Global model explanations and importance values are not causal effects.",
                "When native TreeSHAP is unavailable, the report identifies the gain-importance fallback and leaves SHAP values null.",
            ],
        }
        report_path = root / "phase2_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        model_path = root / "lightgbm_phase2_model.joblib"
        joblib.dump(final_model, model_path, compress=3)
        artifacts = {
            **{name: root / f"{name}.parquet" for name in tables},
            "report": report_path, "model": model_path,
        }
        for name, path in artifacts.items():
            key = f"phase2/runs/{run_id}/{path.name}"
            s3.upload_file(str(path), BUCKET, key)
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if int(head["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 size verification failed: {key}")
            if name in report["artifacts"]:
                report["artifacts"][name]["r2_key"] = key
            print("PHASE2_R2_OK", key, path.stat().st_size)

        # Rewrite report with full R2 artifact keys, then upload run/latest report.
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for key in (f"phase2/runs/{run_id}/phase2_report.json",
                    "phase2/latest/phase2_report.json"):
            s3.upload_file(str(report_path), BUCKET, key,
                           ExtraArgs={"ContentType": "application/json"})
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != report_path.stat().st_size:
                raise RuntimeError(f"R2 report verification failed: {key}")
        for name, path in artifacts.items():
            if name == "report":
                continue
            key = f"phase2/latest/{path.name}"
            s3.upload_file(str(path), BUCKET, key)
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != path.stat().st_size:
                raise RuntimeError(f"R2 latest artifact verification failed: {key}")

        print("PHASE2_SUCCESS", run_id)
        print("PHASE2_SELECTED", json.dumps(report["selection"], sort_keys=True))
        print("PHASE2_OOF_METRICS", json.dumps(report["selected_oof"], sort_keys=True))


if __name__ == "__main__":
    main()
