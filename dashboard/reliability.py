"""Auditable reliability diagnostics for the Home Credit portfolio demo.

These utilities deliberately require labelled outcomes for calibration/fairness and a
reference population for drift/OOD. They never infer those from unlabelled scores.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression


def _validated_arrays(y_true: Iterable, probabilities: Iterable):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("Labels and probabilities must be non-empty 1D arrays of equal length.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if np.unique(y).size != 2:
        raise ValueError("Both outcome classes are required.")
    return y, p



def feature_timing_gate(audit: pd.DataFrame, feature_columns):
    """Fail closed unless the audit exactly covers the active schema and every row is verified."""
    required = {"feature", "available_at_decision", "evidence_reference", "reviewer", "review_date"}
    if not required.issubset(audit.columns):
        return False
    names = audit["feature"].astype(str)
    expected = [str(x) for x in feature_columns]
    if len(names) != len(expected) or not names.is_unique or set(names) != set(expected):
        return False
    verified = audit["available_at_decision"].astype(str) == "VERIFIED_PRE_DECISION"
    evidence = audit["evidence_reference"].fillna("").astype(str).str.strip().ne("")
    reviewers = audit["reviewer"].fillna("").astype(str).str.strip().ne("")
    review_dates = pd.to_datetime(audit["review_date"], errors="coerce", utc=True).notna()
    return bool((verified & evidence & reviewers & review_dates).all())


def calibration_diagnostics(y_true, probabilities, n_bins: int = 10):
    """Return scalar calibration metrics and equal-frequency risk-decile table."""
    y, p = _validated_arrays(y_true, probabilities)
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    eps = 1e-6
    logits = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    # Logistic recalibration: logit(y) = intercept + slope * logit(prediction).
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    lr.fit(logits.reshape(-1, 1), y)
    prevalence = float(y.mean())
    brier = float(brier_score_loss(y, p))
    baseline_brier = prevalence * (1 - prevalence)
    bins = pd.DataFrame({"label": y, "probability": p})
    bins["risk_decile"] = pd.qcut(
        bins["probability"].rank(method="first"), q=min(n_bins, len(bins)),
        labels=False, duplicates="drop"
    ) + 1
    table = bins.groupby("risk_decile", observed=True).agg(
        applicants=("label", "size"),
        mean_predicted=("probability", "mean"),
        observed_rate=("label", "mean"),
    ).reset_index()
    table["absolute_gap"] = (table["mean_predicted"] - table["observed_rate"]).abs()
    ece = float(
        (table["applicants"] / len(y) * table["absolute_gap"]).sum()
    )
    return {
        "n": int(len(y)),
        "prevalence": prevalence,
        "brier_score": brier,
        "prevalence_baseline_brier": float(baseline_brier),
        "brier_skill_score": (
            float(1 - brier / baseline_brier) if baseline_brier > 0 else None
        ),
        "expected_calibration_error": ece,
        "ece_binning": f"equal-frequency, up to {n_bins} bins",
        "calibration_intercept": float(lr.intercept_[0]),
        "calibration_slope": float(lr.coef_[0, 0]),
        "risk_deciles": table,
    }



def calibration_by_fold(y_true, probabilities, fold_ids, n_bins: int = 10):
    """Summarize calibration separately for pre-defined validation folds."""
    y, p = _validated_arrays(y_true, probabilities)
    folds = pd.Series(fold_ids).reset_index(drop=True)
    if len(folds) != len(y):
        raise ValueError("fold_ids must have the same length as labels.")
    rows = []
    for fold, indices in folds.groupby(folds, sort=True).groups.items():
        idx = np.asarray(list(indices), dtype=int)
        try:
            result = calibration_diagnostics(y[idx], p[idx], n_bins=n_bins)
            rows.append({
                "fold": str(fold), "n": result["n"],
                "prevalence": result["prevalence"], "brier_score": result["brier_score"],
                "brier_skill_score": result["brier_skill_score"],
                "ece": result["expected_calibration_error"],
                "calibration_intercept": result["calibration_intercept"],
                "calibration_slope": result["calibration_slope"],
                "status": "EVALUATED",
            })
        except ValueError as exc:
            rows.append({"fold": str(fold), "n": int(len(idx)), "status": f"NOT_EVALUATED: {exc}"})
    return pd.DataFrame(rows)


def _wilson_interval(successes: int, total: int, z: float = 1.96):
    if total == 0:
        return (np.nan, np.nan)
    rate = successes / total
    denom = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denom
    radius = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denom
    return (float(max(0, centre - radius)), float(min(1, centre + radius)))


def fairness_diagnostics(
    y_true, probabilities, groups, threshold: float = 0.5,
    min_group_size: int = 30, bootstrap_replicates: int = 200, random_state: int = 42,
):
    """Descriptive subgroup metrics with Wilson CIs for FPR/FNR/selection rates.

    The threshold is an explicit analysis parameter, not a recommended lending policy.
    """
    y, p = _validated_arrays(y_true, probabilities)
    g = pd.Series(groups).reset_index(drop=True)
    if len(g) != len(y):
        raise ValueError("groups must have the same length as labels.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates cannot be negative.")
    rng = np.random.default_rng(random_state)
    rows = []
    pred = (p >= threshold).astype(int)
    frame = pd.DataFrame({"y": y, "p": p, "group": g.astype("string").fillna("__MISSING__"), "pred": pred})
    for name, part in frame.groupby("group", dropna=False, sort=True):
        n = len(part)
        if n < min_group_size:
            rows.append({"group": str(name), "n": n, "status": "SUPPRESSED_SMALL_GROUP"})
            continue
        yy, pp, hh = part.y.to_numpy(), part.p.to_numpy(), part.pred.to_numpy()
        tn, fp, fn, tp = confusion_matrix(yy, hh, labels=[0, 1]).ravel()
        fpr_ci = _wilson_interval(int(fp), int(fp + tn))
        fnr_ci = _wilson_interval(int(fn), int(fn + tp))
        selection_ci = _wilson_interval(int(hh.sum()), n)
        auc_value = float(roc_auc_score(yy, pp)) if np.unique(yy).size == 2 else np.nan
        pr_value = float(average_precision_score(yy, pp)) if np.unique(yy).size == 2 else np.nan
        brier_value = float(brier_score_loss(yy, pp))
        boot = {"roc_auc": [], "pr_auc": [], "brier": []}
        if bootstrap_replicates:
            for _ in range(bootstrap_replicates):
                sample = rng.integers(0, n, size=n)
                by, bp = yy[sample], pp[sample]
                if np.unique(by).size == 2:
                    boot["roc_auc"].append(float(roc_auc_score(by, bp)))
                    boot["pr_auc"].append(float(average_precision_score(by, bp)))
                boot["brier"].append(float(brier_score_loss(by, bp)))
        def ci(metric):
            values = boot[metric]
            return (tuple(np.quantile(values, [0.025, 0.975]).astype(float))
                    if len(values) >= max(20, bootstrap_replicates // 2) else (np.nan, np.nan))
        auc_ci, pr_ci, brier_ci = ci("roc_auc"), ci("pr_auc"), ci("brier")
        if np.unique(yy).size == 2:
            group_calibration = calibration_diagnostics(yy, pp)
            group_calibration_values = {
                "calibration_intercept": group_calibration["calibration_intercept"],
                "calibration_slope": group_calibration["calibration_slope"],
                "calibration_ece": group_calibration["expected_calibration_error"],
            }
        else:
            group_calibration_values = {
                "calibration_intercept": np.nan, "calibration_slope": np.nan,
                "calibration_ece": np.nan,
            }
        rows.append({
            "group": str(name), "n": n, "status": "DESCRIPTIVE_ONLY",
            **group_calibration_values,
            "roc_auc": auc_value, "roc_auc_ci95_low": auc_ci[0], "roc_auc_ci95_high": auc_ci[1],
            "pr_auc": pr_value, "pr_auc_ci95_low": pr_ci[0], "pr_auc_ci95_high": pr_ci[1],
            "brier": brier_value, "brier_ci95_low": brier_ci[0], "brier_ci95_high": brier_ci[1],
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else np.nan,
            "fpr_ci95_low": fpr_ci[0], "fpr_ci95_high": fpr_ci[1],
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else np.nan,
            "fnr_ci95_low": fnr_ci[0], "fnr_ci95_high": fnr_ci[1],
            "positive_prediction_rate_at_analysis_threshold": float(hh.mean()),
            "positive_prediction_ci95_low": selection_ci[0], "positive_prediction_ci95_high": selection_ci[1],
        })
    return pd.DataFrame(rows)


def population_stability_index(reference, current, bins: int = 10):
    """Numeric PSI using reference quantile bins; returns NaN for unusable columns."""
    ref = pd.Series(reference).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    cur = pd.Series(current).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(ref) < 20 or len(cur) < 20 or ref.nunique() < 2:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0].astype(float)
    c = np.histogram(cur, bins=edges)[0].astype(float)
    r = np.clip(r / r.sum(), 1e-6, None)
    c = np.clip(c / c.sum(), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def categorical_stability_index(reference, current):
    """Categorical PSI across the union of levels, including missing values."""
    ref = pd.Series(reference).astype("string").fillna("__MISSING__")
    cur = pd.Series(current).astype("string").fillna("__MISSING__")
    if len(ref) < 20 or len(cur) < 20:
        return np.nan
    levels = sorted(set(ref.unique()) | set(cur.unique()))
    if len(levels) > 100:
        return np.nan
    r = ref.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(dtype=float)
    c = cur.value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy(dtype=float)
    r = np.clip(r, 1e-6, None)
    c = np.clip(c, 1e-6, None)
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns=None):
    """Feature-level numeric or categorical PSI with explicit evaluation status."""
    selected = list(columns or sorted(set(reference.columns) & set(current.columns)))
    rows = []
    for col in selected:
        if col not in reference or col not in current:
            rows.append({"feature": col, "feature_type": "unknown", "psi": np.nan, "status": "MISSING_IN_ONE_POPULATION"})
            continue
        numeric = (pd.api.types.is_numeric_dtype(reference[col]) and
                   pd.api.types.is_numeric_dtype(current[col]))
        if numeric:
            value = population_stability_index(reference[col], current[col])
            kind = "numeric"
        else:
            value = categorical_stability_index(reference[col], current[col])
            kind = "categorical"
        status = "EVALUATED" if np.isfinite(value) else "INSUFFICIENT_SAMPLE_OR_HIGH_CARDINALITY"
        rows.append({"feature": col, "feature_type": kind, "psi": value, "status": status})
    return pd.DataFrame(rows)


def fit_ood_detector(reference: pd.DataFrame, contamination: float = 0.01, random_state: int = 42):
    """Fit a numeric-only IsolationForest; caller must retain the reference population."""
    numeric = reference.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] == 0 or len(numeric) < 50:
        raise ValueError("OOD reference needs at least 50 rows and one numeric feature.")
    fit_reference = numeric.sample(n=min(len(numeric), 20000), random_state=random_state)
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    x = imputer.fit_transform(fit_reference)
    detector = IsolationForest(contamination=contamination, random_state=random_state)
    detector.fit(x)
    reference_scores = -detector.score_samples(x)
    threshold = float(np.quantile(reference_scores, 1 - contamination))
    return {"imputer": imputer, "detector": detector, "columns": list(numeric.columns),
            "threshold": threshold, "reference_n": int(len(numeric)), "fit_n": int(len(fit_reference)),
            "contamination": float(contamination)}


def score_ood(detector_bundle, frame: pd.DataFrame):
    columns = detector_bundle["columns"]
    absent = [c for c in columns if c not in frame]
    if absent:
        raise ValueError(f"OOD scoring is missing reference columns: {absent[:10]}")
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x = detector_bundle["imputer"].transform(numeric)
    scores = -detector_bundle["detector"].score_samples(x)
    threshold = detector_bundle["threshold"]
    return pd.DataFrame({"ood_score": scores, "ood_flag": scores > threshold})


def shap_contributions(model, frame: pd.DataFrame, max_rows: int = 1):
    """Optional TreeSHAP contributions. Raises a clear error if SHAP/model is unsupported."""
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError("Install the optional 'shap' dependency to enable local explanations.") from exc
    if len(frame) > max_rows:
        raise ValueError(f"Explain at most {max_rows} row(s) at a time.")
    try:
        explain_frame = frame
        feature_names = list(frame.columns)
        estimator = model
        # For sklearn Pipelines, transform through fitted preprocessing and explain
        # the final tree estimator. The output names are transformed feature names.
        if hasattr(model, "steps") and model.steps:
            estimator = model.steps[-1][1]
            if len(model.steps) > 1:
                transformer = model[:-1]
                explain_frame = transformer.transform(frame)
                if hasattr(transformer, "get_feature_names_out"):
                    feature_names = list(transformer.get_feature_names_out())
                else:
                    feature_names = [f"transformed_feature_{i}" for i in range(explain_frame.shape[1])]
        estimator = getattr(estimator, "booster_", None) or estimator
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(explain_frame)
        if isinstance(values, list):
            values = values[-1]
        arr = np.asarray(values)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
        if len(feature_names) != arr.shape[1]:
            feature_names = [f"feature_{i}" for i in range(arr.shape[1])]
        contributions = pd.DataFrame({"feature": feature_names, "shap_value": arr[0]})
        contributions["direction"] = np.where(contributions["shap_value"] >= 0, "increases model output", "decreases model output")
        return contributions.reindex(contributions.shap_value.abs().sort_values(ascending=False).index)
    except Exception as exc:
        raise RuntimeError(f"TreeSHAP could not explain this model pipeline: {type(exc).__name__}: {exc}") from exc
