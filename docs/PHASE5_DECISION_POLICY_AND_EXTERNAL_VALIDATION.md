# Phase 5 — Decision-policy research and external validation

## Objective

Phase 5 studies how a frozen risk ranking might support a constrained human-review queue. It does **not** retrain LightGBM, refit the calibrator, select a replacement threshold, or authorize credit decisions.

The authoritative Phase 4 source run is 20261204T022712Z (commit c5506c91a1ade99d00c746c97305d2445dfab0c0). The frozen scorer remains the nine-member LightGBM ensemble and its calibrated threshold remains unchanged.

## 1. Independent labelled cohort: current finding

No publicly accessible cohort has been verified as a direct external test for this model.

- The 2018 Home Credit competition test table is unlabelled. The existing labelled application_train cohort is the development source already used in Phases 1–4; its previously evaluated 20% holdout is not a new independent cohort.
- The original TARGET is documented as payment difficulties involving a late payment beyond an unspecified X days on one of the first Y instalments. Since the public definition does not disclose X and Y, a target with a generic name such as “default” cannot be presumed equivalent.
- The newer [Home Credit — Credit Risk Model Stability competition](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data) is a promising **separate** cohort/stability benchmark: it has later application cases (case_id, date_decision, WEEK_NUM), a different relational schema, and a target described as default on a specific credit case after a period. The competition page lists 138 files, approximately 26.77 GB and 2,588 columns. Its target semantics and 456-feature lineage do not match the frozen 2018 scorer on the evidence currently available. It must not be scored by the frozen model or reported as its direct external validation.
- [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) uses SeriousDlqin2yrs, serious delinquency of 90+ days within two years, and a 29-column schema. It is a distinct benchmark, not an equivalent Home Credit TARGET cohort.

The 2024 Stability data may support a separate temporal generalization project with its own point-in-time feature pipeline and model. It would be a new model study, not validation of the frozen 2018 scorer. Review the competition's rules before obtaining or using the data. Avoid copying the full 26.77 GB competition dump into the current R2 bucket; first assess the minimal tables and storage/compute needs.

### Direct external-evaluation acceptance gate

Do not open external labels for model evaluation until the cohort owner/source establishes all of the following:

1. Applicants are independent of the original Home Credit train cohort.
2. The operational target definition and observation horizon match the original TARGET, including the X/Y rule or an authoritative equivalence statement.
3. The target window has fully matured for every included application.
4. All 456 frozen features can be recreated with identical definitions, types, ordering and point-in-time availability.
5. Feature lineage proves that every predictor was available at the application decision time.
6. The source has a documented licence or approved access basis, provenance, cohort dates and label-generation process.

A matching column name is not proof of matching meaning. If any item fails, classify the dataset as a separate benchmark or transferability study. Do not relabel an unlabelled competition test file or approximate missing predictors.

The existing workflow .github/workflows/phase4-external-evaluation.yml remains the sole direct external evaluation gate. It checks the supplied manifest, exact feature schema, applicant-ID disjointness and frozen scorer checksum; it does no fitting, recalibration or threshold selection.

## 2. Capacity-constrained human-review scenarios

### Method

Phase 4 saved calibrated nested out-of-fold risk-decile summaries for each of three outer-CV repeats. Phase 5 uses those summaries to estimate review queues at the top **10%, 20%, 30% and 50%** of applicants, selecting deciles 1 through 1, 2, 3 and 5 respectively (decile 1 is highest risk).

For each repeat and capacity, report:
- number and share of applicants sent to review;
- observed target events captured and missed;
- review precision/yield (events among reviewed applicants);
- event recall/capture (share of all observed events in the review queue);
- false-positive and false-negative rates under the hypothetical “review queue = positive” framing;
- F1 and lift over that repeat's base event rate.

The script validates that each repeat contains all ten ordered deciles and that event/row counts reconcile. It summarizes repeat-level metrics by mean and min/max range. The same applicants appear in each repeat, so it does not pool repeat counts or treat the repeats as independent samples.

### Resolution limitation

Phase 4 stored decile aggregates rather than individual nested out-of-fold scores. Therefore these scenarios can only be estimated at 10-percentage-point boundaries. A 5% capacity cannot be estimated exactly from the saved summaries; it requires regeneration and persistence of row-level nested OOF predictions. Do not interpolate an intra-decile cutoff and present it as observed.

### Interpretation

A top-k review queue is a capacity sensitivity analysis, **not** a new classifier threshold. The frozen calibrated threshold is reported separately and remains unchanged. The queue is not an approval/rejection policy: review decisions require a documented business purpose, human review standards, customer-treatment safeguards, validated operational capacity and applicable legal/compliance review.

Capacities are illustrative because no lender-specific reviewer staffing, review cost, action benefit, or decision framework was supplied. Do not claim a globally optimal capacity or cost-optimal policy.

## 3. Subgroup monitoring

Phase 5 carries forward Phase 4's descriptive subgroup flags for absolute calibration gap and elevated FPR/FNR ratios. It includes sample-size caution and preserves the numeric diagnostic fields. Flags prioritize investigation; they do not establish legal discrimination, causality or fair-lending compliance.

For any flagged group, investigate:
- denominator and event counts, confidence intervals and stability across repeats;
- differences in base event rates, missingness and source/measurement processes;
- whether features are available at application time and valid for the stated decision use;
- whether the result persists in a genuinely independent, mature cohort.

Do not change thresholds or feature treatment by subgroup as a quick fix. Such decisions require a separate legal, statistical and governance assessment.

## 4. Frozen-model and evaluation safeguards

- The Phase 4 nine-member scorer, feature definitions, calibrator and threshold are immutable during Phase 5.
- Capacity analysis reads only the saved Phase 4 nested OOF decile/subgroup artifacts; it does not load or execute the model.
- The original Phase 1 holdout is not used.
- No model selection, hyperparameter search, refitting, recalibration, external-label threshold selection or subgroup thresholding occurs.
- A later compatible external cohort must be scored once using the frozen scorer, calibrator and threshold, and reported without any post-label changes.

## 5. Limitations and permitted use

Current evidence is retrospective and derived from the historical competition cohort. Phase 2 selected the shallow_trees configuration on the same development pool, so Phase 4 nested CV does not erase that earlier selection optimism. The 2018 target's exact X/Y values remain undisclosed in the public dictionary. No new independent labelled cohort has been evaluated.

The model is suitable for portfolio research and risk-ranking experiments only. Do not use current outputs for automated credit approvals, rejections, pricing, limit changes, collections prioritization or adverse action. The model has not passed external validation, policy approval or a formal fair-lending/legal review.

## 6. Reproducible execution

Run the Phase 5 GitHub Actions workflow with the exact Phase 4 source run ID:

~~~bash
PHASE4_RUN_ID=20261204T022712Z python scripts/phase5_decision_policy.py
~~~

The workflow reads:
- phase4/reliability/runs/<run-id>/phase4_reliability_report.json
- phase4/reliability/runs/<run-id>/nested_risk_deciles.parquet
- phase4/reliability/runs/<run-id>/nested_subgroup_metrics.parquet
- the frozen manifest referenced by that report.

It writes versioned CSV/JSON artifacts and latest/ pointers beneath phase5/decision_policy/ in the private R2 bucket. It refuses a mismatched run ID, missing nested-validation guarantees, a non-nine-member model manifest, or a changed frozen threshold.
