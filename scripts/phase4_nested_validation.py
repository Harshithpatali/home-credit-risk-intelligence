"""Nested threshold validation, historical subgroup review and scorer freeze."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

try:
    from . import phase2_lightgbm_diagnostics as phase2
    from . import phase3_model_validation as phase3
except ImportError:
    import phase2_lightgbm_diagnostics as phase2
    import phase3_model_validation as phase3

BUCKET = os.getenv("R2_BUCKET", "home-credit-risk-data")
TRAIN_KEY = "features/latest/features_train.parquet"
PHASE3_PREFIX = "phase3/validation/latest"
PHASE1_HOLDOUT_SEED = 42
SELECTED_CONFIG = "shallow_trees"
OUTER_SPLITS = 3
INNER_SPLITS = 3
REPEAT_SEEDS = (20261210, 20261211, 20261212)
AUDIT_FIELDS = phase3.AUDIT_FIELDS
MIN_SUBGROUP_N = 500
CI_Z = 1.959963984540054


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def wilson_interval(events: int, n: int, z: float = CI_Z):
    if n <= 0:
        return None, None
    rate = events / n
    denom = 1.0 + z * z / n
    center = (rate + z * z / (2.0 * n)) / denom
    radius = z * np.sqrt((rate * (1.0 - rate) + z * z / (4.0 * n)) / n) / denom
    return float(max(0.0, center - radius)), float(min(1.0, center + radius))


def ratio(a: int, b: int):
    return float(a / b) if b else None


def fit_platt(y, probabilities):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1.0 - 1e-7)
    z = np.log(p / (1.0 - p))

    def objective(theta):
        eta = theta[0] + theta[1] * z
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 1e-9 * np.sum(theta ** 2))

    result = minimize(objective, np.array([0.0, 1.0]), method="BFGS")
    if not np.all(np.isfinite(result.x)):
        raise RuntimeError("Platt calibration returned non-finite parameters.")
    return {"intercept": float(result.x[0]), "slope": float(result.x[1]),
            "optimizer_success": bool(result.success), "optimizer_message": str(result.message)}


def apply_platt(probabilities, calibration):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1.0 - 1e-7)
    z = np.log(p / (1.0 - p))
    return expit(calibration["intercept"] + calibration["slope"] * z)


def best_f1_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        np.asarray(y, dtype=int), np.asarray(probabilities, dtype=float)
    )
    if len(thresholds) == 0:
        return 0.5, 0.0
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2.0 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def probability_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1.0 - 1e-7)
    return {"pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p))}


def binary_metrics(y, p, threshold):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(p, dtype=float) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    plo, phi = wilson_interval(int(tp), int(tp + fp))
    rlo, rhi = wilson_interval(int(tp), int(tp + fn))
    flo, fhi = wilson_interval(int(fp), int(fp + tn))
    nlo, nhi = wilson_interval(int(fn), int(fn + tp))
    return {
        "n": int(len(y)), "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "precision_ci95_low": plo, "precision_ci95_high": phi,
        "recall": float(recall_score(y, pred, zero_division=0)),
        "recall_ci95_low": rlo, "recall_ci95_high": rhi,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive_rate": ratio(int(fp), int(fp + tn)),
        "false_positive_rate_ci95_low": flo, "false_positive_rate_ci95_high": fhi,
        "false_negative_rate": ratio(int(fn), int(fn + tp)),
        "false_negative_rate_ci95_low": nlo, "false_negative_rate_ci95_high": nhi,
        "specificity": ratio(int(tn), int(tn + fp)),
        "positive_prediction_rate": float(pred.mean()),
    }


def binary_metrics_from_predictions(y, predictions):
    """Summarize per-row nested decisions made with each row's outer-fold threshold."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(predictions, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    plo, phi = wilson_interval(int(tp), int(tp + fp))
    rlo, rhi = wilson_interval(int(tp), int(tp + fn))
    flo, fhi = wilson_interval(int(fp), int(fp + tn))
    nlo, nhi = wilson_interval(int(fn), int(fn + tp))
    return {
        "n": int(len(y)), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "precision_ci95_low": plo, "precision_ci95_high": phi,
        "recall": float(recall_score(y, pred, zero_division=0)),
        "recall_ci95_low": rlo, "recall_ci95_high": rhi,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive_rate": ratio(int(fp), int(fp + tn)),
        "false_positive_rate_ci95_low": flo, "false_positive_rate_ci95_high": fhi,
        "false_negative_rate": ratio(int(fn), int(fn + tp)),
        "false_negative_rate_ci95_low": nlo, "false_negative_rate_ci95_high": nhi,
        "specificity": ratio(int(tn), int(tn + fp)),
        "positive_prediction_rate": float(pred.mean()),
    }


def calibration_bins(y, p, repeat):
    frame = pd.DataFrame({"target": np.asarray(y, dtype=int),
                          "probability": np.asarray(p, dtype=float)})
    frame["bin"] = pd.qcut(frame["probability"].rank(method="first"),
                           q=min(10, len(frame)), labels=False, duplicates="drop") + 1
    rows = []
    for bin_id, group in frame.groupby("bin", sort=True):
        n, events = int(len(group)), int(group["target"].sum())
        lo, hi = wilson_interval(events, n)
        rows.append({"repeat": repeat, "bin": int(bin_id), "n": n, "events": events,
                     "mean_predicted_probability": float(group["probability"].mean()),
                     "observed_positive_rate": float(group["target"].mean()),
                     "observed_rate_ci95_low": lo, "observed_rate_ci95_high": hi,
                     "absolute_calibration_gap": float(abs(group["probability"].mean() - group["target"].mean()))})
    return pd.DataFrame(rows)


def risk_decile_bins(y, p, repeat):
    frame = pd.DataFrame({"target": np.asarray(y, dtype=int),
                          "probability": np.asarray(p, dtype=float)})
    frame["ascending"] = pd.qcut(frame["probability"].rank(method="first"),
                                 q=min(10, len(frame)), labels=False, duplicates="drop")
    frame["risk_decile"] = 10 - frame["ascending"].astype(int)
    prevalence = float(frame["target"].mean())
    total_events = int(frame["target"].sum())
    rows, cumulative = [], 0
    for decile, group in frame.groupby("risk_decile", sort=True):
        n, events = int(len(group)), int(group["target"].sum())
        cumulative += events
        lo, hi = wilson_interval(events, n)
        rows.append({
            "repeat": repeat, "risk_decile": int(decile), "n": n, "events": events,
            "mean_predicted_probability": float(group["probability"].mean()),
            "observed_positive_rate": float(group["target"].mean()),
            "observed_rate_ci95_low": lo, "observed_rate_ci95_high": hi,
            "lift_vs_development_prevalence": float(group["target"].mean() / prevalence) if prevalence else None,
            "event_capture_pct": 100.0 * events / total_events if total_events else None,
            "cumulative_event_capture_pct": 100.0 * cumulative / total_events if total_events else None,
        })
    return pd.DataFrame(rows)


ENSEMBLE_SEED_STRIDE = 100_000


def ensemble_member_seed(ensemble_seed, ensemble_index, outer_fold, inner_fold):
    """Derive collision-free member seeds; frozen scoring uses outer_fold=1."""
    return int(
        ensemble_seed + ensemble_index * ENSEMBLE_SEED_STRIDE
        + outer_fold * 100 + inner_fold
    )


def fit_development_ensemble(
    x, y, model_factory, seeds=REPEAT_SEEDS, inner_splits=INNER_SPLITS
):
    """Fit a frozen ensemble using the same member count/seed scheme as nested CV."""
    x = x.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=np.int8)).reset_index(drop=True)
    ensembles = []
    for ensemble_index, seed in enumerate(seeds):
        splitter = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=int(seed + 1001)
        )
        members = []
        for fold, (train_idx, _) in enumerate(splitter.split(x, y), start=1):
            model = model_factory(
                x.iloc[train_idx].reset_index(drop=True),
                ensemble_member_seed(seed, ensemble_index, 1, fold),
            )
            model.fit(x.iloc[train_idx], y.iloc[train_idx])
            members.append(model)
        ensembles.append(members)
    return ensembles


def predict_development_ensemble(models, frame):
    """Average positive-class probabilities from every frozen ensemble member."""
    frame = frame.reset_index(drop=True)
    member_scores = [
        model.predict_proba(frame)[:, 1]
        for seed_models in models for model in seed_models
    ]
    if not member_scores:
        raise ValueError("Frozen ensemble must contain at least one model.")
    return np.mean(np.vstack(member_scores), axis=0)


def nested_threshold_cv(
    x, y, model_factory, outer_seeds=REPEAT_SEEDS,
    outer_splits=OUTER_SPLITS, inner_splits=INNER_SPLITS,
    inner_ensemble_seeds=REPEAT_SEEDS,
):
    """Evaluate each outer fold with the same repeated-CV ensemble size as the frozen scorer."""
    x = x.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=np.int8)).reset_index(drop=True)
    if not inner_ensemble_seeds:
        raise ValueError("At least one inner ensemble seed is required.")
    repeats, fold_rows, threshold_rows = [], [], []
    for repeat, seed in enumerate(outer_seeds, start=1):
        outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
        raw_oof = np.full(len(y), np.nan, dtype=float)
        calibrated_oof = np.full(len(y), np.nan, dtype=float)
        threshold_pred = np.zeros(len(y), dtype=bool)
        fold_ids = np.full(len(y), -1, dtype=np.int8)
        for outer_fold, (outer_train, outer_valid) in enumerate(outer.split(x, y), start=1):
            x_train = x.iloc[outer_train].reset_index(drop=True)
            y_train = y.iloc[outer_train].reset_index(drop=True)
            x_valid = x.iloc[outer_valid]
            inner_oof_by_seed = []
            valid_scores = []
            for ensemble_seed in inner_ensemble_seeds:
                inner = StratifiedKFold(
                    n_splits=inner_splits, shuffle=True,
                    random_state=int(ensemble_seed + 1000 + outer_fold),
                )
                inner_oof_seed = np.full(len(y_train), np.nan, dtype=float)
                for inner_fold, (inner_train, inner_valid) in enumerate(
                    inner.split(x_train, y_train), start=1
                ):
                    model = model_factory(
                        x_train.iloc[inner_train],
                        ensemble_member_seed(
                            ensemble_seed,
                            list(inner_ensemble_seeds).index(ensemble_seed),
                            outer_fold,
                            inner_fold,
                        ),
                    )
                    model.fit(x_train.iloc[inner_train], y_train.iloc[inner_train])
                    inner_oof_seed[inner_valid] = model.predict_proba(
                        x_train.iloc[inner_valid]
                    )[:, 1]
                    valid_scores.append(model.predict_proba(x_valid)[:, 1])
                if not np.isfinite(inner_oof_seed).all():
                    raise RuntimeError("Inner OOF probabilities are incomplete.")
                inner_oof_by_seed.append(inner_oof_seed)
            if not inner_oof_by_seed or not np.isfinite(np.vstack(inner_oof_by_seed)).all():
                raise RuntimeError("Repeated inner OOF probabilities are incomplete.")
            # Each applicant contributes one held-out prediction per inner-CV seed.
            inner_oof = np.mean(np.vstack(inner_oof_by_seed), axis=0)
            calibrator = fit_platt(y_train.to_numpy(), inner_oof)
            inner_calibrated = apply_platt(inner_oof, calibrator)
            threshold, train_f1 = best_f1_threshold(y_train.to_numpy(), inner_calibrated)
            # Outer validation uses every fitted member: repeats x inner folds.
            outer_raw = np.mean(np.vstack(valid_scores), axis=0)
            outer_calibrated = apply_platt(outer_raw, calibrator)
            raw_oof[outer_valid] = outer_raw
            calibrated_oof[outer_valid] = outer_calibrated
            threshold_pred[outer_valid] = outer_calibrated >= threshold
            fold_ids[outer_valid] = outer_fold
            metrics = {
                "repeat": repeat, "outer_fold": outer_fold,
                "outer_train_n": int(len(outer_train)), "inner_oof_n": int(len(y_train)),
                "outer_validation_n": int(len(outer_valid)),
                "outer_validation_ensemble_member_count": int(len(valid_scores)),
                "inner_threshold_train_f1": float(train_f1),
                "calibration_intercept": calibrator["intercept"],
                "calibration_slope": calibrator["slope"],
                **probability_metrics(y.iloc[outer_valid], outer_calibrated),
                **{f"nested_{k}": v for k, v in binary_metrics(
                    y.iloc[outer_valid], outer_calibrated, threshold
                ).items() if k not in {"n", "threshold"}},
                "fixed_0_5_f1": float(f1_score(
                    y.iloc[outer_valid], outer_calibrated >= 0.5, zero_division=0
                )),
            }
            fold_rows.append(metrics)
            threshold_rows.append({
                "repeat": repeat, "outer_fold": outer_fold, "threshold": threshold,
                "inner_train_f1": train_f1, "calibration_intercept": calibrator["intercept"],
                "calibration_slope": calibrator["slope"],
            })
            print("PHASE4_NESTED_FOLD", json.dumps(metrics, sort_keys=True))
        if not np.isfinite(raw_oof).all() or not np.isfinite(calibrated_oof).all():
            raise RuntimeError("Outer OOF probabilities are incomplete.")
        repeats.append({
            "repeat": repeat, "seed": int(seed),
            "raw_oof": raw_oof, "calibrated_oof": calibrated_oof,
            "threshold_predictions": threshold_pred, "fold_ids": fold_ids,
        })
    return repeats, pd.DataFrame(fold_rows), pd.DataFrame(threshold_rows)


def subgroup_metrics(frame, y, p, predictions):
    y, p, predictions = np.asarray(y, dtype=int), np.asarray(p, dtype=float), np.asarray(predictions, dtype=bool)
    rows = []
    for field in AUDIT_FIELDS:
        if field not in frame:
            continue
        values = frame[field].astype("string").fillna("Missing").astype(str).to_numpy()
        for value in sorted(pd.unique(values)):
            mask = values == value
            gy, gp, gpred = y[mask], p[mask], predictions[mask]
            n, events = len(gy), int(gy.sum())
            elo, ehi = wilson_interval(events, n)
            tn, fp, fn, tp = confusion_matrix(gy, gpred, labels=[0, 1]).ravel()
            fprlo, fprhi = wilson_interval(int(fp), int(fp + tn))
            fnrlo, fnrhi = wilson_interval(int(fn), int(fn + tp))
            plo, phi = wilson_interval(int(tp), int(tp + fp))
            rlo, rhi = wilson_interval(int(tp), int(tp + fn))
            bins = calibration_bins(gy, gp, 0) if n >= 100 else pd.DataFrame()
            ece = float(np.average(bins.absolute_calibration_gap, weights=bins.n)) if not bins.empty else None
            both = len(np.unique(gy)) == 2
            rows.append({
                "feature": field, "group": value, "n": int(n), "events": events,
                "positive_rate": float(gy.mean()), "positive_rate_ci95_low": elo,
                "positive_rate_ci95_high": ehi,
                "mean_predicted_probability": float(gp.mean()),
                "calibration_gap_predicted_minus_observed": float(gp.mean() - gy.mean()),
                "absolute_calibration_gap": float(abs(gp.mean() - gy.mean())),
                "brier": float(brier_score_loss(gy, gp)), "ece_equal_frequency": ece,
                "pr_auc": float(average_precision_score(gy, gp)) if both else None,
                "roc_auc": float(roc_auc_score(gy, gp)) if both else None,
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                "precision": float(precision_score(gy, gpred, zero_division=0)),
                "precision_ci95_low": plo, "precision_ci95_high": phi,
                "recall": float(recall_score(gy, gpred, zero_division=0)),
                "recall_ci95_low": rlo, "recall_ci95_high": rhi,
                "f1": float(f1_score(gy, gpred, zero_division=0)),
                "false_positive_rate": ratio(int(fp), int(fp + tn)),
                "false_positive_rate_ci95_low": fprlo, "false_positive_rate_ci95_high": fprhi,
                "false_negative_rate": ratio(int(fn), int(fn + tp)),
                "false_negative_rate_ci95_low": fnrlo, "false_negative_rate_ci95_high": fnrhi,
                "positive_prediction_rate": float(gpred.mean()),
                "small_sample_caution": bool(n < MIN_SUBGROUP_N),
            })
    return pd.DataFrame(rows)


def json_safe_records(frame: pd.DataFrame):
    """Convert dataframe records to JSON-safe Python values, replacing NaN/NaT with null."""
    safe = frame.astype(object).where(pd.notna(frame), None)
    return safe.to_dict(orient="records")


def review_existing_subgroups(existing):
    review = existing.copy()
    review["abs_calibration_gap"] = pd.to_numeric(
        review["mean_prediction_minus_observed_rate"], errors="coerce"
    ).abs()
    columns = {
        "calibration_gap_rank": ("abs_calibration_gap", False),
        "false_negative_rate_rank": ("false_negative_rate_at_cross_fitted_threshold", False),
        "false_positive_rate_rank": ("false_positive_rate_at_cross_fitted_threshold", False),
        "brier_rank": ("brier", False),
        "recall_rank": ("recall_at_cross_fitted_threshold", True),
        "precision_rank": ("precision_at_cross_fitted_threshold", True),
    }
    for name, (col, ascending) in columns.items():
        numeric = pd.to_numeric(review[col], errors="coerce")
        # Undefined rates in all-positive/all-negative tiny groups remain in the
        # audit table and rank after defined observations; never drop the group.
        ranks = numeric.rank(method="min", ascending=ascending, na_option="bottom")
        review[name] = ranks.fillna(len(review) + 1).astype(int)
    review["screening_priority_count"] = (
        (review["calibration_gap_rank"] <= 8).astype(int)
        + (review["false_negative_rate_rank"] <= 8).astype(int)
        + (review["false_positive_rate_rank"] <= 8).astype(int)
        + (review["brier_rank"] <= 8).astype(int)
    )
    review["screening_note"] = np.where(
        review["small_sample_caution"].astype(bool),
        "Small group: interpret uncertainty intervals cautiously",
        "Descriptive screening only; not a fair-lending determination",
    )
    return review.sort_values(["screening_priority_count", "abs_calibration_gap"],
                              ascending=[False, False]).reset_index(drop=True)


def add_global_error_rate_ratios(subgroups, y, predictions):
    """Compare subgroup and overall error rates under identical nested decisions."""
    overall = binary_metrics_from_predictions(y, predictions)
    global_fpr = overall["false_positive_rate"]
    global_fnr = overall["false_negative_rate"]
    reviewed = subgroups.copy()
    reviewed_fpr = pd.to_numeric(reviewed["false_positive_rate"], errors="coerce")
    reviewed_fnr = pd.to_numeric(reviewed["false_negative_rate"], errors="coerce")
    reviewed["fpr_ratio_to_global"] = (
        reviewed_fpr / global_fpr
        if global_fpr is not None and np.isfinite(global_fpr) and global_fpr > 0
        else np.nan
    )
    reviewed["fnr_ratio_to_global"] = (
        reviewed_fnr / global_fnr
        if global_fnr is not None and np.isfinite(global_fnr) and global_fnr > 0
        else np.nan
    )
    return reviewed, overall


def require_external_manifest(metadata):
    """Fail closed unless the cohort has a traceable, independently reviewed evidence bundle.

    Boolean manifest flags are attestations, not proof. The evaluator additionally
    verifies the referenced evidence bundle and every artifact checksum before scoring.
    """
    required = (
        "source_name", "source_documentation_uri", "license_or_access_basis",
        "cohort_start_date", "cohort_end_date", "target_name", "target_definition",
        "target_observation_window", "target_maturity_confirmed",
        "features_available_at_application", "feature_pipeline_version",
        "independent_of_home_credit_train", "reviewed_for_target_compatibility",
        "evidence_bundle_r2_key", "reviewer", "reviewed_at_utc",
        "feature_schema_sha256", "point_in_time_audit_status",
    )
    missing = [k for k in required if k not in metadata or metadata[k] in (None, "")]
    if missing:
        raise ValueError(f"External cohort manifest missing required evidence fields: {missing}")
    if metadata["target_name"] != "TARGET":
        raise ValueError("External cohort target column must be TARGET.")
    for flag in ("target_maturity_confirmed", "features_available_at_application",
                 "independent_of_home_credit_train", "reviewed_for_target_compatibility"):
        if metadata[flag] is not True:
            raise ValueError(f"External cohort manifest requires {flag}=true.")
    if metadata["point_in_time_audit_status"] != "passed":
        raise ValueError("Point-in-time lineage audit has not passed; refusing external evaluation.")
    if not str(metadata["reviewer"]).strip():
        raise ValueError("A named reviewer is required.")
    if not str(metadata["reviewed_at_utc"]).endswith("Z"):
        raise ValueError("reviewed_at_utc must be an explicit UTC timestamp ending in Z.")
    schema_digest = str(metadata["feature_schema_sha256"])
    if len(schema_digest) != 64 or any(ch not in "0123456789abcdef" for ch in schema_digest.lower()):
        raise ValueError("feature_schema_sha256 must be a SHA-256 hex digest.")


def upload(s3, local: Path, key: str, content_type=None):
    extra = {"ContentType": content_type} if content_type else {}
    s3.upload_file(str(local), BUCKET, key, ExtraArgs=extra or None)
    size = int(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"])
    if size != local.stat().st_size:
        raise RuntimeError(f"R2 size verification failed: {key}")
    return {"r2_key": key, "bytes": size, "sha256": sha256_file(local)}


def assert_frozen_baseline_is_protected(s3, allow_refreeze: bool = False):
    """Prevent an ordinary Phase 4 run from replacing an existing frozen baseline.

    Re-freezing is an explicit governance action, never an automatic consequence
    of a new Phase 3 publication or a routine manual dispatch.
    """
    response = s3.list_objects_v2(
        Bucket=BUCKET, Prefix="phase4/frozen/latest/", MaxKeys=100
    )
    existing = sorted(
        item["Key"] for item in response.get("Contents", [])
        if item.get("Key")
    )
    if existing and not allow_refreeze:
        raise RuntimeError(
            "Phase 4 baseline is already frozen. Refusing to overwrite "
            f"phase4/frozen/latest/: {existing}. Set PHASE4_ALLOW_REFREEZE=true "
            "only after a documented governance review."
        )
    return existing


def main():
    s3 = phase2.get_s3()
    allow_refreeze = os.getenv("PHASE4_ALLOW_REFREEZE", "").strip().lower() == "true"
    existing_frozen_keys = assert_frozen_baseline_is_protected(
        s3, allow_refreeze=allow_refreeze
    )
    print("PHASE4_FREEZE_GUARD", json.dumps({
        "existing_frozen_keys": existing_frozen_keys,
        "allow_refreeze": allow_refreeze,
        "baseline_action": "explicit_refreeze" if existing_frozen_keys else "initial_freeze",
    }, sort_keys=True))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="home-credit-phase4-") as tmp:
        root = Path(tmp)
        sources = {
            "train": TRAIN_KEY,
            "subgroups": f"{PHASE3_PREFIX}/subgroup_metrics.parquet",
            "calibration": f"{PHASE3_PREFIX}/calibration_bins.parquet",
            "deciles": f"{PHASE3_PREFIX}/risk_deciles.parquet",
            "phase3_report": f"{PHASE3_PREFIX}/phase3_validation_report.json",
        }
        local = {}
        for name, key in sources.items():
            suffix = ".json" if name == "phase3_report" else (".joblib" if name == "model" else ".parquet")
            path = root / (name + suffix)
            s3.head_object(Bucket=BUCKET, Key=key)
            s3.download_file(BUCKET, key, str(path))
            local[name] = path

        phase3_source_report = json.loads(local["phase3_report"].read_text(encoding="utf-8"))
        phase3_source_run_id = phase3_source_report.get("run_id", "unknown")
        data = pd.read_parquet(local["train"])
        if "TARGET" not in data or "SK_ID_CURR" not in data:
            raise ValueError("Training parquet must contain TARGET and SK_ID_CURR.")
        if data["SK_ID_CURR"].isna().any() or data["SK_ID_CURR"].duplicated().any():
            raise ValueError("SK_ID_CURR must be complete and unique.")
        if data["TARGET"].isna().any() or set(data["TARGET"].unique()) != {0, 1}:
            raise ValueError("TARGET must be complete and binary.")
        y_all = data.pop("TARGET").astype("int8").reset_index(drop=True)
        ids_all = data.pop("SK_ID_CURR").astype("int64").reset_index(drop=True)
        x_all, infinity_counts = phase2.replace_infinite_values(data.reset_index(drop=True))
        dev_idx, old_holdout_idx = phase2.phase2_development_indices(y_all)
        x = x_all.iloc[dev_idx].reset_index(drop=True)
        y = y_all.iloc[dev_idx].reset_index(drop=True)
        ids = ids_all.iloc[dev_idx].reset_index(drop=True)
        config = phase2.CONFIGS[SELECTED_CONFIG]
        factory = lambda fold_x, seed: phase2.build_pipeline(fold_x, overrides=config, seed=seed)

        repeats, fold_metrics, fold_thresholds = nested_threshold_cv(x, y, factory)
        raw_matrix = np.column_stack([r["raw_oof"] for r in repeats])
        calibrated_matrix = np.column_stack([r["calibrated_oof"] for r in repeats])
        threshold_matrix = np.column_stack([r["threshold_predictions"] for r in repeats])
        mean_raw = raw_matrix.mean(axis=1)
        mean_calibrated = calibrated_matrix.mean(axis=1)
        majority_pred = threshold_matrix.mean(axis=1) >= 0.5

        # Final scorer calibration/threshold are frozen on development-only nested OOF scores.
        global_calibration = fit_platt(y.to_numpy(), mean_raw)
        calibrated_for_freeze = apply_platt(mean_raw, global_calibration)
        frozen_threshold, frozen_threshold_f1 = best_f1_threshold(y.to_numpy(), calibrated_for_freeze)
        nested_threshold_median = float(fold_thresholds["threshold"].median())

        existing_subgroups = pd.read_parquet(local["subgroups"])
        existing_calibration = pd.read_parquet(local["calibration"])
        existing_deciles = pd.read_parquet(local["deciles"])
        if len(existing_subgroups) != 76:
            raise RuntimeError(f"Expected 76 existing Phase 3 subgroup rows, found {len(existing_subgroups)}.")
        if not {"observed_rate_ci95_low", "observed_rate_ci95_high"}.issubset(existing_calibration.columns):
            raise RuntimeError("Existing calibration bins are missing Wilson confidence intervals.")
        subgroup_review = review_existing_subgroups(existing_subgroups)
        calibration_review = existing_calibration.sort_values(
            "absolute_calibration_gap", ascending=False
        ).reset_index(drop=True)
        decile_review = existing_deciles.copy()
        ci = decile_review.apply(
            lambda row: wilson_interval(int(row["events"]), int(row["n"])), axis=1
        )
        decile_review["observed_rate_ci95_low"] = [v[0] for v in ci]
        decile_review["observed_rate_ci95_high"] = [v[1] for v in ci]

        nested_repeat_metrics, nested_calibration_tables, nested_decile_tables = [], [], []
        for r in repeats:
            repeat = int(r["repeat"])
            p = r["calibrated_oof"]
            nested_repeat_metrics.append({
                "repeat": repeat, **probability_metrics(y.to_numpy(), p),
                "nested_threshold_operating": binary_metrics_from_predictions(
                    y.to_numpy(), r["threshold_predictions"]
                ),
                "top_decile_lift": float(
                    risk_decile_bins(y.to_numpy(), p, repeat)
                    .loc[lambda d: d.risk_decile == 1, "lift_vs_development_prevalence"].iloc[0]
                ),
            })
            nested_calibration_tables.append(calibration_bins(y.to_numpy(), p, repeat))
            nested_decile_tables.append(risk_decile_bins(y.to_numpy(), p, repeat))
        nested_calibration = pd.concat(nested_calibration_tables, ignore_index=True)
        nested_deciles = pd.concat(nested_decile_tables, ignore_index=True)
        nested_subgroups = subgroup_metrics(x, y.to_numpy(), mean_calibrated, majority_pred)
        # Keep the frozen-scorer threshold diagnostic separate. Subgroup error
        # ratios must use the exact same per-applicant nested decisions as the
        # subgroup numerators; mixing threshold rules makes the ratios invalid.
        global_operating = binary_metrics(y.to_numpy(), mean_calibrated, frozen_threshold)
        nested_subgroups, nested_reference_operating = add_global_error_rate_ratios(
            nested_subgroups, y.to_numpy(), majority_pred
        )
        nested_subgroups["large_calibration_gap_flag"] = nested_subgroups["absolute_calibration_gap"] >= 0.01
        nested_subgroups["elevated_error_rate_flag"] = (
            (nested_subgroups["fpr_ratio_to_global"] >= 2.0)
            | (nested_subgroups["fnr_ratio_to_global"] >= 2.0)
        )

        # Freeze a development-only ensemble with the same 3x3 model count,
        # member seed scheme, probability averaging, calibration and threshold path.
        frozen_models = fit_development_ensemble(x, y, factory)
        feature_names = list(map(str, x.columns))
        for seed_models in frozen_models:
            for member in seed_models:
                if hasattr(member, "feature_names_in_") and list(map(str, member.feature_names_in_)) != feature_names:
                    raise ValueError("Frozen ensemble member feature schema mismatch.")
        ensemble_count = int(sum(len(group) for group in frozen_models))
        expected_ensemble_count = len(REPEAT_SEEDS) * INNER_SPLITS
        if ensemble_count != expected_ensemble_count:
            raise RuntimeError(
                f"Frozen ensemble has {ensemble_count} members; expected {expected_ensemble_count}."
            )
        model_path = root / "development_refit_lightgbm_ensemble.joblib"
        joblib.dump(frozen_models, model_path, compress=3)
        model_sha = sha256_file(model_path)
        frozen_scorer = {
            "models": frozen_models,
            "ensemble_model_count": ensemble_count,
            "ensemble_seeds": list(map(int, REPEAT_SEEDS)),
            "ensemble_inner_splits": int(INNER_SPLITS),
            "ensemble_aggregation": "arithmetic_mean_positive_class_probability",
            "feature_names": feature_names,
            "calibration": global_calibration,
            "threshold": float(frozen_threshold),
            "development_refit_model_sha256": model_sha,
        }
        scorer_path = root / "frozen_lightgbm_scorer.joblib"
        joblib.dump(frozen_scorer, scorer_path, compress=3)
        scorer_sha = sha256_file(scorer_path)

        manifest = {
            "project": "Home Credit Risk Intelligence",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "selected_phase2_configuration": SELECTED_CONFIG,
            "development_refit_model_file": model_path.name,
            "scoring_architecture": "Development-only repeated 3-fold ensemble (3 repeat seeds x 3 inner folds = 9 members); average member positive-class probabilities, then apply frozen Platt calibration and threshold.",
            "ensemble_model_count": ensemble_count,
            "ensemble_seeds": list(map(int, REPEAT_SEEDS)),
            "ensemble_inner_splits": int(INNER_SPLITS),
            "ensemble_aggregation": "arithmetic_mean_positive_class_probability",
            "development_refit_model_sha256": model_sha,
            "development_refit_rows": int(len(y)),
            "phase1_holdout_rows_excluded_from_model_fit": int(len(old_holdout_idx)),
            "frozen_scorer_file": scorer_path.name,
            "frozen_scorer_sha256": scorer_sha,
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "calibration": global_calibration,
            "frozen_threshold": float(frozen_threshold),
            "threshold_selection": "Maximum F1 on mean nested OOF calibrated scores from the development pool only.",
            "frozen_threshold_f1_on_development_oof": float(frozen_threshold_f1),
            "median_nested_fold_threshold": nested_threshold_median,
            "policy_approved": False,
            "external_evaluation_must_not_recalibrate_or_rethreshold": True,
            "external_cohort_status": "blocked_pending_compatible_independent_labelled_cohort",
            "phase1_holdout_rows_excluded_from_phase4_cv": int(len(old_holdout_idx)),
        }
        manifest_path = root / "frozen_model_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        report = {
            "project": "Home Credit Risk Intelligence",
            "phase": "4 — nested threshold validation, subgroup review and freeze",
            "run_id": run_id,
            "protocol": {
                "outer_cv": f"{len(REPEAT_SEEDS)} repeats of {OUTER_SPLITS}-fold stratified CV",
                "inner_cv": f"{len(REPEAT_SEEDS)} repeats of {INNER_SPLITS}-fold stratified CV inside each outer training fold; one held-out score per applicant per repeat is averaged for calibration and threshold fitting",
                "outer_validation_ensemble_member_count": int(len(REPEAT_SEEDS) * INNER_SPLITS),
                "outer_validation_probability_aggregation": "arithmetic mean across every inner-fold model from every inner-CV repeat",
                "calibrator_and_threshold_fit_only_on_outer_training_inner_oof": True,
                "outer_validation_labels_used_for_threshold_selection": False,
                "phase1_holdout_rows_excluded": int(len(old_holdout_idx)),
                "phase2_configuration_frozen": True,
                "frozen_model_refit_on_development_rows_only": True,
                "frozen_scoring_architecture_matches_nested_validation": bool(ensemble_count == len(REPEAT_SEEDS) * INNER_SPLITS),
                "frozen_ensemble_model_count": ensemble_count,
                "previously_evaluated_holdout_used_for_model_fit": False,
                "hyperparameter_search": False,
                "kaggle_test_labels_used": False,
            },
            "data": {
                "labelled_rows_total": int(len(y_all)), "phase4_cv_rows": int(len(y)),
                "phase1_holdout_rows_excluded": int(len(old_holdout_idx)),
                "feature_count": int(x.shape[1]), "positive_rate": float(y.mean()),
                "infinite_values_converted_to_missing": int(sum(infinity_counts.values())),
            },
            "nested_repeat_metrics": nested_repeat_metrics,
            "nested_fold_metrics": fold_metrics.to_dict(orient="records"),
            "nested_fold_thresholds": fold_thresholds.to_dict(orient="records"),
            "frozen_calibration_and_threshold": {
                "calibration": global_calibration, "threshold": float(frozen_threshold),
                "threshold_train_f1": float(frozen_threshold_f1),
                "nested_fold_threshold_median": nested_threshold_median,
                "development_oof_operating_metrics": global_operating,
                "note": "Diagnostic threshold only, not an approved lending policy. Freeze before external cohort labels are accessed.",
            },
            "existing_phase3_subgroup_review": {
                "source_run_id": phase3_source_run_id,
                "rows_reviewed": int(len(existing_subgroups)),
                "highest_calibration_gap": json_safe_records(subgroup_review.head(10)),
                "highest_fnr": json_safe_records(subgroup_review.sort_values(
                    "false_negative_rate_at_cross_fitted_threshold", ascending=False, na_position="last"
                ).head(10)),
                "highest_fpr": json_safe_records(subgroup_review.sort_values(
                    "false_positive_rate_at_cross_fitted_threshold", ascending=False, na_position="last"
                ).head(10)),
                "undefined_rate_groups_retained": int(
                    subgroup_review[[
                        "false_negative_rate_at_cross_fitted_threshold",
                        "false_positive_rate_at_cross_fitted_threshold",
                    ]].isna().any(axis=1).sum()
                ),
            },
            "existing_phase3_calibration_worst_bins": json_safe_records(calibration_review.head(10)),
            "existing_phase3_risk_deciles_with_wilson_ci": json_safe_records(decile_review),
            "new_nested_subgroup_reference_operating_metrics": nested_reference_operating,
            "new_nested_subgroup_ratio_reference": (
                "Overall FPR/FNR use the same per-applicant majority-vote nested decisions "
                "as subgroup FPR/FNR; frozen-threshold diagnostics are reported separately."
            ),
            "new_nested_subgroup_metrics": json_safe_records(nested_subgroups),
            "new_nested_calibration_bins": json_safe_records(nested_calibration),
            "new_nested_risk_deciles": json_safe_records(nested_deciles),
            "external_evaluation": {
                "status": "blocked_no_compatible_new_labelled_cohort_yet",
                "reason": (
                    "The original public Home Credit competition test table has no labels. "
                    "Public alternatives found have different target definitions and/or feature schemas."
                ),
                "required_source": (
                    "A later, independently sourced and licensed cohort with the same Home Credit TARGET meaning, "
                    "matured labels and the identical frozen 456-feature pipeline."
                ),
            },
            "limitations": [
                "The shallow_trees configuration was selected on this same development pool in Phase 2; nested CV improves threshold/calibration evaluation but does not undo prior configuration-selection optimism.",
                "Each outer-validation prediction averages 3 inner-CV repeats x 3 folds (9 model probabilities), matching the frozen nine-member scorer count and probability aggregation. For inner calibration/threshold fitting, each applicant contributes one held-out probability per repeat; the previously evaluated 20% holdout is excluded from every fit.",
                "The original Phase 1 20% holdout was previously evaluated and is excluded; it is not a fresh independent test.",
                "Subgroup differences are descriptive, not a legal fair-lending determination.",
                "The diagnostic threshold is not a cost-optimal or approved lending policy.",
                "No compatible external labelled cohort was found or evaluated in this run.",
            ],
        }

        outputs = {
            "nested_fold_metrics.parquet": fold_metrics,
            "nested_fold_thresholds.parquet": fold_thresholds,
            "nested_calibration_bins.parquet": nested_calibration,
            "nested_risk_deciles.parquet": nested_deciles,
            "nested_subgroup_metrics.parquet": nested_subgroups,
            "phase3_subgroup_review_all_76.parquet": subgroup_review,
            "phase3_calibration_review_30_bins.parquet": calibration_review,
            "phase3_risk_deciles_with_wilson_ci.parquet": decile_review,
        }
        artifact_meta = {}
        for filename, frame in outputs.items():
            path = root / filename
            frame.to_parquet(path, index=False, compression="zstd")
            artifact_meta[filename] = upload(
                s3, path, f"phase4/reliability/runs/{run_id}/{filename}",
                "application/vnd.apache.parquet"
            )
        scorer_key = "phase4/frozen/latest/frozen_lightgbm_scorer.joblib"
        upload(s3, scorer_path, scorer_key, "application/octet-stream")
        model_key = "phase4/frozen/latest/development_refit_lightgbm.joblib"
        upload(s3, model_path, model_key, "application/octet-stream")
        manifest["frozen_scorer_r2_key"] = scorer_key
        manifest["development_refit_model_r2_key"] = model_key
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        upload(s3, manifest_path, f"phase4/frozen/runs/{run_id}/frozen_model_manifest.json", "application/json")
        report["frozen_manifest_r2_key"] = "phase4/frozen/latest/frozen_model_manifest.json"
        report["frozen_scorer_r2_key"] = scorer_key
        report["development_refit_model_r2_key"] = model_key
        report["artifacts"] = artifact_meta
        report_path = root / "phase4_reliability_report.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        upload(s3, report_path, f"phase4/reliability/runs/{run_id}/phase4_reliability_report.json", "application/json")
        upload(s3, report_path, "phase4/reliability/latest/phase4_reliability_report.json", "application/json")
        upload(s3, manifest_path, "phase4/frozen/latest/frozen_model_manifest.json", "application/json")
        print("PHASE4_SUCCESS", run_id)
        print("PHASE4_SUMMARY", json.dumps({
            "nested_repeat_metrics": nested_repeat_metrics,
            "nested_threshold_median": nested_threshold_median,
            "frozen_threshold": frozen_threshold,
            "prior_subgroup_rows_reviewed": len(existing_subgroups),
            "subgroup_high_priority": json_safe_records(subgroup_review.head(8)),
            "external_cohort_status": report["external_evaluation"]["status"],
            "frozen_scorer_key": scorer_key,
            "development_refit_model_key": model_key,
            "frozen_ensemble_model_count": ensemble_count,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
