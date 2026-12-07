"""Clean application-only LightGBM/CatBoost challenger benchmark.

This phase intentionally excludes historical aggregate tables because the current
Home Credit 2018 history sources do not prove application-time availability. It
compares development-only ranking and cross-fitted calibration; it never promotes
a scorer or defines a lending policy.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.inference import add_application_semantic_features

try:
    from . import phase2_lightgbm_diagnostics as phase2
except ImportError:
    import phase2_lightgbm_diagnostics as phase2

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
MANIFEST_KEY = "features/latest/feature_manifest.json"
SEEDS = (20261217, 20261218, 20261219)
SPLITS = 3
CALIBRATION_FOLDS = 5
EPS = 1e-6
RATIO_FEATURES = {
    "CREDIT_TO_INCOME": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
    "ANNUITY_TO_INCOME": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
    "CREDIT_TO_ANNUITY": ("AMT_CREDIT", "AMT_ANNUITY"),
    "GOODS_TO_CREDIT": ("AMT_GOODS_PRICE", "AMT_CREDIT"),
}
PROXY_ADJACENT_FIELDS = {
    "CODE_GENDER", "DAYS_BIRTH", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "NAME_INCOME_TYPE",
    "NAME_TYPE_SUITE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
    "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
    "REGION_POPULATION_RELATIVE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
}


def get_s3():
    required = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT_URL")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing R2 configuration: {', '.join(missing)}")
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"], region_name="auto")


def is_identifier_feature(name: str) -> bool:
    """Catch raw ID keys, DuckDB collision suffixes and ID-key aggregates."""
    value = str(name).strip().upper()
    canonical = re.sub(r"_\d+$", "", value)
    if canonical in {"SK_ID", "SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU", "TARGET"}:
        return True
    normalized = value.lower()
    return bool(re.search(
        r"(?:^|_)sk_id_(?:curr|prev|bureau)(?:_\d+)?_(?:mean|min|max|sum|std)$",
        normalized,
    ))


def add_application_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Create only ratios from application-table fields available at application."""
    data = frame.copy()
    for name, (numerator, denominator) in RATIO_FEATURES.items():
        if numerator in data.columns and denominator in data.columns:
            num = pd.to_numeric(data[numerator], errors="coerce")
            den = pd.to_numeric(data[denominator], errors="coerce").replace(0, np.nan)
            data[name] = (num / den).replace([np.inf, -np.inf], np.nan)
    return data


def application_feature_frame(
    train: pd.DataFrame, application_columns: list[str]
) -> pd.DataFrame:
    """Extract the audited application-level schema and reject ID-derived features."""
    if not application_columns:
        raise ValueError("Feature manifest does not declare application_feature_columns.")
    if len(application_columns) != len(set(application_columns)):
        raise ValueError("Application feature manifest contains duplicate names.")
    forbidden = [name for name in application_columns if is_identifier_feature(name)]
    if forbidden:
        raise ValueError(f"Identifier-derived application features are forbidden: {forbidden[:10]}")
    missing = [name for name in application_columns if name not in train.columns]
    if missing:
        raise ValueError(
            f"Feature table is missing {len(missing)} application features: {missing[:15]}"
        )
    frame = train.loc[:, application_columns].copy()
    frame = add_application_semantic_features(frame)
    frame = add_application_ratios(frame)
    for column in frame.select_dtypes(include=["number"]).columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    if frame.isna().all(axis=1).any():
        rows = np.flatnonzero(frame.isna().all(axis=1).to_numpy())[:10].tolist()
        raise ValueError(f"Application-only rows have no usable values: {rows}")
    return frame


def make_feature_variants(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Predeclare interpretable application feature-family ablations."""
    columns = list(frame.columns)
    variants = {
        "lgbm_application_all": columns,
        "lgbm_application_without_external_scores": [
            c for c in columns if not c.startswith("EXT_SOURCE")
        ],
        "lgbm_application_without_derived_ratios": [
            c for c in columns if c not in RATIO_FEATURES
        ],
        "lgbm_application_without_sensitive_adjacent": [
            c for c in columns if c not in PROXY_ADJACENT_FIELDS
        ],
        "catboost_application_all": columns,
    }
    for name, selected in variants.items():
        if not selected:
            raise ValueError(f"Feature ablation {name} removed every feature.")
        if len(selected) != len(set(selected)):
            raise ValueError(f"Feature ablation {name} contains duplicate columns.")
    return variants


def select_feature_columns(
    training_frame: pd.DataFrame, policy: str = "baseline"
) -> list[str]:
    """Fit quality filters on a training fold only, never on its validation fold."""
    if policy not in {"baseline", "missing_99_5", "low_info_98"}:
        raise ValueError(f"Unknown feature quality policy: {policy}")
    if training_frame.empty:
        raise ValueError("Feature-quality selection requires training rows.")

    non_constant = [
        column for column in training_frame.columns
        if training_frame[column].nunique(dropna=False) > 1
    ]
    if policy == "baseline":
        selected = non_constant
    elif policy == "missing_99_5":
        missing_rate = training_frame.isna().mean()
        selected = [
            column for column in non_constant
            if float(missing_rate[column]) < 0.995
        ]
    else:
        missing_rate = training_frame.isna().mean()
        selected = [
            column for column in non_constant
            if not (
                float(missing_rate[column]) >= 0.98
                and int(training_frame[column].nunique(dropna=True)) <= 3
            )
        ]
    if not selected:
        raise ValueError(f"Feature-quality policy {policy} removed every feature.")
    return selected


def prepare_catboost_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keep native categorical columns; normalize missing categories for CatBoost."""
    result = frame.copy()
    categorical = []
    for column in result.columns:
        if pd.api.types.is_bool_dtype(result[column].dtype):
            result[column] = result[column].astype("int8")
        elif pd.api.types.is_numeric_dtype(result[column].dtype):
            result[column] = pd.to_numeric(result[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
        else:
            categorical.append(column)
            result[column] = (
                result[column].astype("string").fillna("__MISSING__").astype(str)
            )
    return result, categorical


def probability_metrics(y, probabilities) -> dict[str, float]:
    p = np.clip(np.asarray(probabilities, dtype=float), EPS, 1 - EPS)
    target = np.asarray(y, dtype=int)
    return {
        "pr_auc": float(average_precision_score(target, p)),
        "roc_auc": float(roc_auc_score(target, p)),
        "brier": float(brier_score_loss(target, p)),
        "log_loss": float(log_loss(target, p, labels=[0, 1])),
    }


def capacity_metrics(y, probabilities) -> dict[str, dict[str, float | int]]:
    target = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    total_events = int(target.sum())
    prevalence = float(target.mean())
    output = {}
    for capacity in (0.01, 0.05, 0.10, 0.20):
        count = max(1, int(np.ceil(len(target) * capacity)))
        events = int(target[order[:count]].sum())
        output[f"top_{int(capacity * 100)}pct"] = {
            "applicants_reviewed": count,
            "events_captured": events,
            "precision_at_capacity": float(events / count),
            "recall_at_capacity": float(events / total_events) if total_events else 0.0,
            "lift_vs_development_prevalence": (
                float((events / count) / prevalence) if prevalence else 0.0
            ),
        }
    return output


def logit(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def crossfit_sigmoid(y, probabilities, seed: int) -> np.ndarray:
    """Out-of-fold Platt calibration of already out-of-fold model probabilities."""
    target = np.asarray(y, dtype=int)
    raw = np.asarray(probabilities, dtype=float)
    splitter = StratifiedKFold(
        n_splits=CALIBRATION_FOLDS, shuffle=True, random_state=seed
    )
    calibrated = np.full(len(target), np.nan, dtype=float)
    for train_idx, valid_idx in splitter.split(raw.reshape(-1, 1), target):
        calibrator = LogisticRegression(
            C=1e6, solver="lbfgs", max_iter=2000
        ).fit(logit(raw[train_idx]), target[train_idx])
        calibrated[valid_idx] = calibrator.predict_proba(logit(raw[valid_idx]))[:, 1]
    if not np.isfinite(calibrated).all():
        raise RuntimeError("Cross-fitted calibration produced incomplete probabilities.")
    return calibrated


def build_lightgbm(frame: pd.DataFrame, seed: int, overrides: dict | None = None):
    default_parameters = {
        "num_leaves": 31,
        "max_depth": 7,
        "min_child_samples": 150,
        "reg_alpha": 0.1,
        "reg_lambda": 5.0,
    }
    return phase2.build_pipeline(
        frame,
        overrides={**default_parameters, **(overrides or {})},
        seed=seed,
    )


def build_catboost(seed: int):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=650,
        depth=7,
        learning_rate=0.035,
        l2_leaf_reg=8.0,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=seed,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )


def evaluate_candidate(
    name: str,
    frame: pd.DataFrame,
    y: pd.Series,
    *,
    model_type: str = "lightgbm",
    lgbm_overrides: dict | None = None,
    category_columns: list[str] | None = None,
    feature_filter: str = "baseline",
) -> dict:
    splitter = RepeatedStratifiedKFold(
        n_splits=SPLITS, n_repeats=len(SEEDS), random_state=SEEDS[0]
    )
    oof_by_repeat = [np.full(len(y), np.nan, dtype=float) for _ in SEEDS]
    fold_rows = []
    for split_index, (train_idx, valid_idx) in enumerate(splitter.split(frame, y)):
        repeat_index = split_index // SPLITS
        fold_index = split_index % SPLITS + 1
        seed = int(SEEDS[repeat_index] + fold_index)
        x_train, x_valid = frame.iloc[train_idx], frame.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
        if model_type == "catboost":
            if feature_filter != "baseline":
                raise ValueError("CatBoost challenger currently uses the unfiltered application schema.")
            selected_fold_columns = list(x_train.columns)
            model = build_catboost(seed)
            model.fit(x_train, y_train, cat_features=category_columns or [])
        elif model_type == "lightgbm":
            selected_fold_columns = select_feature_columns(x_train, feature_filter)
            x_train = x_train.loc[:, selected_fold_columns]
            x_valid = x_valid.loc[:, selected_fold_columns]
            model = build_lightgbm(x_train, seed, lgbm_overrides)
            model.fit(x_train, y_train)
        else:
            raise ValueError(f"Unsupported challenger model type: {model_type}")
        probabilities = np.asarray(model.predict_proba(x_valid), dtype=float)[:, 1]
        if not np.isfinite(probabilities).all() or (
            (probabilities < 0) | (probabilities > 1)
        ).any():
            raise RuntimeError(f"{name} produced invalid probabilities.")
        oof_by_repeat[repeat_index][valid_idx] = probabilities
        fold_rows.append({
            "candidate": name,
            "repeat": repeat_index + 1,
            "fold": fold_index,
            "feature_filter": feature_filter,
            "feature_count_before_filter": int(frame.shape[1]),
            "feature_count_after_filter": int(len(selected_fold_columns)),
            "removed_features": [
                column for column in frame.columns if column not in selected_fold_columns
            ],
            **probability_metrics(y_valid, probabilities),
        })
        print(
            "PHASE6_FOLD",
            json.dumps(fold_rows[-1], sort_keys=True),
        )

    repeat_rows = []
    calibrated_predictions = {}
    for repeat_index, raw in enumerate(oof_by_repeat, start=1):
        if not np.isfinite(raw).all():
            raise RuntimeError(f"{name} repeat {repeat_index} has incomplete OOF predictions.")
        calibrated = crossfit_sigmoid(
            y.to_numpy(), raw, seed=int(SEEDS[repeat_index - 1] + 700)
        )
        repeat_rows.append({
            "candidate": name,
            "repeat": repeat_index,
            "raw": probability_metrics(y, raw),
            "sigmoid_crossfit": probability_metrics(y, calibrated),
            "raw_capacity": capacity_metrics(y, raw),
            "sigmoid_capacity": capacity_metrics(y, calibrated),
        })
        calibrated_predictions[str(repeat_index)] = calibrated
    return {
        "candidate": name,
        "feature_filter": feature_filter,
        "fold_metrics": fold_rows,
        "repeat_metrics": repeat_rows,
        "raw_oof_predictions": oof_by_repeat,
        "calibrated_oof_predictions": calibrated_predictions,
    }


def select_development_candidates(
    candidate_specs: dict, candidate_reports: dict
) -> tuple[str, str, list[str]]:
    """Choose only predeclared full-feature model challengers for the scorer.

    Feature-family ablations and quality-filter sensitivities remain diagnostic
    evidence. They cannot silently enact a new feature policy or remove
    sensitive-adjacent fields from the deployed portfolio scorer.
    """
    promotion_candidates = [
        name for name, spec in candidate_specs.items()
        if spec.get("promotion_eligible", False)
    ]
    if not promotion_candidates:
        raise ValueError("No predeclared promotion-eligible model candidates were evaluated.")
    missing_reports = sorted(set(promotion_candidates) - set(candidate_reports))
    if missing_reports:
        raise ValueError(f"Promotion candidates are missing benchmark reports: {missing_reports}")
    if not candidate_reports:
        raise ValueError("No candidate reports were supplied.")

    best_candidate = max(
        promotion_candidates,
        key=lambda name: candidate_reports[name]["metrics"]["raw"]["pr_auc"]["mean"],
    )
    diagnostic_best = max(
        candidate_reports,
        key=lambda name: candidate_reports[name]["metrics"]["raw"]["pr_auc"]["mean"],
    )
    return best_candidate, diagnostic_best, promotion_candidates


def summarize_candidate(result: dict) -> dict:
    metrics = ("pr_auc", "roc_auc", "brier", "log_loss")
    summary = {}
    for mode in ("raw", "sigmoid_crossfit"):
        summary[mode] = {}
        for metric in metrics:
            values = [
                row[mode][metric] for row in result["repeat_metrics"]
            ]
            summary[mode][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
    return summary


def main():
    s3 = get_s3()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with __import__("tempfile").TemporaryDirectory(prefix="home-credit-phase6-") as tmp:
        root = Path(tmp)
        train_path = root / "features_train.parquet"
        manifest_path = root / "feature_manifest.json"
        s3.download_file(BUCKET, TRAIN_KEY, str(train_path))
        s3.download_file(BUCKET, MANIFEST_KEY, str(manifest_path))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("point_in_time_status") != "not_proven":
            raise RuntimeError("Unexpected point-in-time status; review the feature manifest.")
        train = pd.read_parquet(train_path)
        if "TARGET" not in train or "SK_ID_CURR" not in train:
            raise ValueError("Training parquet must contain TARGET and SK_ID_CURR.")
        if train["SK_ID_CURR"].isna().any() or train["SK_ID_CURR"].duplicated().any():
            raise ValueError("Training applicant IDs must be non-null and unique.")
        if train["TARGET"].isna().any() or set(train["TARGET"].unique()) != {0, 1}:
            raise ValueError("TARGET must be complete and binary.")
        leaked = [
            column for column in train.columns
            if column not in {"SK_ID_CURR", "TARGET"} and is_identifier_feature(column)
        ]
        if leaked:
            raise RuntimeError(
                "Identifier-derived model fields remain in the engineered feature table: "
                f"{leaked[:20]}. Re-run corrected feature engineering before modelling."
            )
        app_columns = [
            str(name) for name in manifest.get("application_feature_columns", [])
        ]
        x = application_feature_frame(train, app_columns)
        x, _ = phase2.replace_infinite_values(x)
        y_all = train["TARGET"].astype("int8").reset_index(drop=True)
        development_idx, prior_holdout_idx = phase2.phase2_development_indices(y_all)
        x_dev = x.iloc[development_idx].reset_index(drop=True)
        y_dev = y_all.iloc[development_idx].reset_index(drop=True)
        if len(prior_holdout_idx) == 0 or set(development_idx) & set(prior_holdout_idx):
            raise RuntimeError("Development/previous-holdout split is invalid.")

        feature_variants = make_feature_variants(x_dev)
        all_application_columns = feature_variants["lgbm_application_all"]
        candidate_specs = {
            "lgbm_application_all": {
                "promotion_eligible": True,
                "columns": all_application_columns, "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 31, "max_depth": 7, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": None,
                },
            },
            "lgbm_application_regularized": {
                "promotion_eligible": True,
                "columns": all_application_columns, "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 15, "max_depth": 5, "min_child_samples": 200,
                    "reg_alpha": 0.25, "reg_lambda": 8.0, "class_weight": None,
                },
            },
            "lgbm_application_higher_capacity": {
                "promotion_eligible": True,
                "columns": all_application_columns, "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 63, "max_depth": 9, "min_child_samples": 100,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": None,
                },
            },
            "lgbm_application_balanced": {
                "promotion_eligible": True,
                "columns": all_application_columns, "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 31, "max_depth": 7, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": "balanced",
                },
            },
            "lgbm_application_without_external_scores": {
                "promotion_eligible": False,
                "columns": feature_variants["lgbm_application_without_external_scores"],
                "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 31, "max_depth": 7, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": None,
                },
            },
            "lgbm_application_without_derived_ratios": {
                "promotion_eligible": False,
                "columns": feature_variants["lgbm_application_without_derived_ratios"],
                "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 31, "max_depth": 7, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": None,
                },
            },
            "lgbm_application_without_sensitive_adjacent": {
                "promotion_eligible": False,
                "columns": feature_variants["lgbm_application_without_sensitive_adjacent"],
                "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 31, "max_depth": 7, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": None,
                },
            },
            "catboost_application_all": {
                "promotion_eligible": True,
                "columns": all_application_columns, "model_type": "catboost",
                "parameters": {
                    "iterations": 650, "depth": 7, "learning_rate": 0.035,
                    "l2_leaf_reg": 8.0, "loss_function": "Logloss",
                },
                "feature_filter": "baseline",
            },
            "lgbm_application_missing_99_5_sensitivity": {
                "promotion_eligible": False,
                "columns": all_application_columns, "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 31, "max_depth": 7, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": None,
                },
                "feature_filter": "missing_99_5",
            },
            "lgbm_application_low_info_98_sensitivity": {
                "promotion_eligible": False,
                "columns": all_application_columns, "model_type": "lightgbm",
                "parameters": {
                    "num_leaves": 31, "max_depth": 7, "min_child_samples": 150,
                    "reg_alpha": 0.1, "reg_lambda": 5.0, "class_weight": None,
                },
                "feature_filter": "low_info_98",
            },
        }
        report_variants = {}
        evaluation_results = {}
        for candidate, spec in candidate_specs.items():
            columns = spec["columns"]
            frame = x_dev.loc[:, columns].copy()
            category_columns = None
            if spec["model_type"] == "catboost":
                frame, category_columns = prepare_catboost_frame(frame)
            result = evaluate_candidate(
                candidate,
                frame,
                y_dev,
                model_type=spec["model_type"],
                lgbm_overrides=spec["parameters"] if spec["model_type"] == "lightgbm" else None,
                category_columns=category_columns,
                feature_filter=spec.get("feature_filter", "baseline"),
            )
            evaluation_results[candidate] = result
            selected_fold_counts = [
                row["feature_count_after_filter"] for row in result["fold_metrics"]
            ]
            report_variants[candidate] = {
                "model_type": spec["model_type"],
                "promotion_eligible": bool(spec.get("promotion_eligible", False)),
                "parameters": spec["parameters"],
                "feature_filter": result["feature_filter"],
                "feature_count": int(np.median(selected_fold_counts)),
                "feature_count_before_filter": len(columns),
                "feature_counts_after_filter_by_fold": selected_fold_counts,
                "feature_columns_before_filter": columns,
                "metrics": summarize_candidate(result),
                "fold_metrics": result["fold_metrics"],
                "repeat_metrics": result["repeat_metrics"],
            }
            print("PHASE6_CANDIDATE", json.dumps({
                "candidate": candidate,
                "model_type": spec["model_type"],
                "feature_count": len(columns),
                "metrics": report_variants[candidate]["metrics"],
            }, sort_keys=True))

        # Select a development challenger on mean repeated-OOF PR-AUC.
        # This creates a portfolio-only scorer; it does not authorize lending use.
        try:
            best_candidate, diagnostic_best_candidate, promotion_candidates = (
                select_development_candidates(candidate_specs, report_variants)
            )
        except ValueError as exc:
            raise RuntimeError(f"Candidate selection failed: {exc}") from exc
        selected_spec = candidate_specs[best_candidate]
        selected_columns = list(selected_spec["columns"])
        final_frame = x.loc[:, selected_columns].copy()
        if selected_spec.get("feature_filter", "baseline") != "baseline":
            selected_columns = select_feature_columns(
                final_frame, selected_spec["feature_filter"]
            )
            final_frame = final_frame.loc[:, selected_columns]
        else:
            selected_columns = select_feature_columns(final_frame, "baseline")
            final_frame = final_frame.loc[:, selected_columns]
        selected_category_columns = []
        if selected_spec["model_type"] == "catboost":
            final_frame, selected_category_columns = prepare_catboost_frame(final_frame)
            final_model = build_catboost(20261299)
            final_model.fit(final_frame, y_all)
        else:
            final_model = build_lightgbm(
                final_frame, 20261299, selected_spec["parameters"]
            )
            final_model.fit(final_frame, y_all)

        selected_raw_oof = np.mean(
            np.vstack(evaluation_results[best_candidate]["raw_oof_predictions"]),
            axis=0,
        )
        final_calibrator = LogisticRegression(
            C=1e6, solver="lbfgs", max_iter=2000
        ).fit(logit(selected_raw_oof), y_dev)
        selected_ratio_features = [
            name for name in RATIO_FEATURES if name in selected_columns
        ]
        bundle = {
            "model": final_model,
            "calibrator": final_calibrator,
            "calibration_method": "sigmoid",
            "candidate": best_candidate,
            "model_type": selected_spec["model_type"],
            "feature_columns": list(selected_columns),
            "feature_count": int(len(selected_columns)),
            "ratio_features": selected_ratio_features,
            "categorical_columns": selected_category_columns,
            "model_version": run_id,
            "target": "TARGET",
            "positive_class": 1,
            "threshold": None,
            "status": "portfolio_demo_not_approved_for_lending",
            "feature_scope": "application_only",
            "uses_historical_aggregates": False,
            "point_in_time_status": "application_table_only_timing_not_independently_audited",
            "training_rows": int(len(y_all)),
            "selection_development_rows": int(len(y_dev)),
            "training_source_sha256": __import__("hashlib").sha256(train_path.read_bytes()).hexdigest(),
            "calibration_protocol": (
                "Sigmoid calibrator fitted on mean repeated outer-OOF predictions from the "
                "development pool; transfer to final full-labelled-data refit is approximate."
            ),
        }
        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "6 — identifier-clean, application-only model challenger benchmark",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "data": {
                "labelled_rows_total": int(len(train)),
                "development_rows": int(len(x_dev)),
                "previous_phase1_holdout_rows_excluded": int(len(prior_holdout_idx)),
                "application_feature_count_before_ratios": int(len(app_columns)),
                "application_feature_count_with_ratios_and_sentinel_flag": int(x_dev.shape[1]),
                "employment_sentinel_value": 365243,
                "employment_sentinel_rows": int(x_dev["DAYS_EMPLOYED_ANOMALY"].sum()) if "DAYS_EMPLOYED_ANOMALY" in x_dev else 0,
                "employment_sentinel_policy": "derive DAYS_EMPLOYED_ANOMALY and set model DAYS_EMPLOYED to missing; raw R2 source files remain unchanged",
                "historical_aggregate_features_used": False,
                "kaggle_test_used": False,
                "point_in_time_status": "application_table_only_timing_not_independently_audited",
            },
            "feature_integrity": {
                "identifier_derived_columns_found": leaked,
                "historical_aggregate_identifier_guard": True,
                "employment_sentinel": {
                    "value": 365243,
                    "derived_flag": "DAYS_EMPLOYED_ANOMALY",
                    "model_value": "DAYS_EMPLOYED set to missing for sentinel rows",
                    "raw_data_modified": False,
                },
                "feature_groups": {
                    "external_source_scores": [
                        c for c in x_dev.columns if c.startswith("EXT_SOURCE")
                    ],
                    "application_ratios": [
                        c for c in x_dev.columns if c in RATIO_FEATURES
                    ],
                    "sensitive_adjacent_proxy_audit_fields": [
                        c for c in x_dev.columns if c in PROXY_ADJACENT_FIELDS
                    ],
                },
            },
            "protocol": {
                "outer_validation": f"{len(SEEDS)} repeats of {SPLITS}-fold stratified OOF",
                "model_selection_pool": "Reconstructed Phase 1 80% development pool only",
                "previous_phase1_holdout_used": False,
                "preprocessing": "Fold-fitted native CatBoost categorical handling and fold-fitted LightGBM imputation/one-hot pipeline",
                "calibration": f"{CALIBRATION_FOLDS}-fold cross-fitted sigmoid calibration applied to outer OOF predictions",
                "threshold_optimization": False,
                "automated_hyperparameter_search": False,
                "predeclared_lightgbm_configuration_comparison": [
                    "shallow regularized", "stronger regularization", "higher capacity",
                    "class_weight=balanced",
                ],
                "feature_family_ablations": True,
                "feature_quality_filters": {
                    "baseline": "remove constants using the training fold only",
                    "missing_99_5": "remove features with >=99.5% missingness using the training fold only",
                    "low_info_98": "remove constants and features with >=98% missingness and <=3 observed values using the training fold only",
                },
            },
            "candidates": report_variants,
            "development_best_candidate_for_review_only": best_candidate,
            "diagnostic_best_candidate_not_eligible_for_scorer": diagnostic_best_candidate,
            "promotion_eligible_candidates": promotion_candidates,
            "diagnostic_ablation_and_filter_candidates_are_not_eligible_for_automatic_feature_policy_changes": True,
            "promotion_decision": "application_only_portfolio_bundle_published_not_approved_for_lending",
            "bundle": {
                "model_type": bundle["model_type"],
                "candidate": bundle["candidate"],
                "feature_count": bundle["feature_count"],
                "ratio_features": bundle["ratio_features"],
                "calibration_method": bundle["calibration_method"],
                "status": bundle["status"],
            },
            "promotion_blockers": [
                "The historical aggregate lineage remains point_in_time_status=not_proven; this phase avoids those fields rather than claiming they are safe.",
                "The Home Credit 2018 application source does not provide a verified decision timestamp for a temporal evaluation.",
                "No compatible independent, fully matured external labelled cohort is available.",
                "The Phase 1 random holdout was previously evaluated and is excluded from this development comparison.",
                "Feature-family ablations involving sensitive-adjacent or proxy fields are descriptive diagnostics, not fairness certification or a basis for automatic feature removal.",
            ],
        }
        import hashlib
        import joblib

        bundle_path = Path("artifacts/home_credit_inference_bundle.joblib")
        report_path = Path("artifacts/phase6_clean_application_benchmark_report.json")
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, bundle_path, compress=3)
        bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        report["bundle"].update({
            "file": bundle_path.name,
            "bytes": bundle_path.stat().st_size,
            "sha256": bundle_sha,
        })
        report_path.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        outputs = [
            (
                bundle_path,
                f"phase6/clean-application-benchmark/runs/{run_id}/application_only_inference_bundle.joblib",
                "application/octet-stream",
            ),
            (
                bundle_path,
                "phase6/clean-application-benchmark/latest/application_only_inference_bundle.joblib",
                "application/octet-stream",
            ),
            (
                report_path,
                f"phase6/clean-application-benchmark/runs/{run_id}/phase6_clean_application_benchmark_report.json",
                "application/json",
            ),
            (
                report_path,
                "phase6/clean-application-benchmark/latest/phase6_clean_application_benchmark_report.json",
                "application/json",
            ),
        ]
        for local_path, key, content_type in outputs:
            s3.upload_file(
                str(local_path), BUCKET, key,
                ExtraArgs={"ContentType": content_type},
            )
            if int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]) != local_path.stat().st_size:
                raise RuntimeError(f"R2 artifact verification failed: {key}")
            print("PHASE6_R2_OK", key)
        print("PHASE6_SUCCESS", run_id)
        print("PHASE6_SUMMARY", json.dumps({
            "development_best_candidate_for_review_only": best_candidate,
            "diagnostic_best_candidate_not_eligible_for_scorer": diagnostic_best_candidate,
            "promotion_eligible_candidates": promotion_candidates,
            "candidate_mean_pr_auc": {
                name: result["metrics"]["raw"]["pr_auc"]["mean"]
                for name, result in report_variants.items()
            },
            "promotion_decision": "application_only_portfolio_bundle_published_not_approved_for_lending",
            "previous_phase1_holdout_rows_excluded": len(prior_holdout_idx),
        }, sort_keys=True))


if __name__ == "__main__":
    main()
