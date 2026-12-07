# Phase 5 — Temporal evaluation, calibration transfer and responsible-use audit

## Status

**Temporal evaluation: blocked pending a valid dated, matured cohort.** The original Home Credit Default Risk 2018 application tables do not expose a verified application-decision timestamp. The existing historical-table aggregates also have `point_in_time_status=not_proven`. A random split, repeated stratified OOF run, or nested stratified CV is not a time-based evaluation and must not be presented as one.

The public Home Credit Credit Risk Model Stability (2024) dataset has `date_decision` and `WEEK_NUM`, but it is a different competition cohort with a different target/schema. It is suitable for a separately specified temporal stability study after its terms are reviewed; it is not a matured, label-compatible temporal holdout for the frozen 2018 scorer.

## Required temporal protocol

A temporal evaluation may start only when a versioned, licensed cohort is available with:
- an application decision timestamp for every applicant;
- an outcome observation window and a verified maturity timestamp;
- a binary target whose operational definition matches the evaluated model;
- applicant identifiers disjoint from model development and calibration data;
- feature values reconstructed strictly as-of the decision timestamp;
- source documentation, licence/access basis, cohort boundaries and lineage;
- a feature schema and pipeline version compatible with the frozen scorer.

Predeclare chronological boundaries before opening labels:
1. **Development/training:** earliest period, used for model fitting and feature decisions.
2. **Calibration:** a later period, used only to fit the probability calibrator.
3. **Temporal validation:** a subsequent matured period, used to select no parameters and fit no calibrator.
4. **Final untouched evaluation:** the latest fully matured period, opened once after the model, feature pipeline, calibration procedure and all analysis choices are frozen.

Do not use a label until its full outcome window has elapsed. Exclude immature right-censored applications rather than treating them as negatives. Keep applicant and linked-account entities disjoint where repeated applications can cross boundaries. Report cohort sizes, event counts, excluded immature rows, date ranges and source checksums.

## Calibration transfer

The Phase 2F sigmoid fitted to repeated OOF predictions and applied to the final refit model is a development approximation. Phase 4's nested inner-OOF Platt calibration is a stronger development-only procedure, but it is not temporal calibration-transfer evidence.

For the temporal protocol:
- fit the calibrator on the calibration period only;
- freeze its parameters before scoring temporal validation and final evaluation;
- report raw and calibrated Brier score, log loss, calibration-in-the-large/intercept, calibration slope, equal-frequency reliability bins and Wilson intervals;
- report calibration by calendar subperiod and sufficiently large customer segments;
- do not refit or recalibrate after viewing final evaluation labels.

A calibration method is not accepted merely because its fitted intercept/slope look close to ideal on its own fitting data.

## Subgroup, error and stability analysis

Phase 3/4 already provide descriptive subgroup performance and calibration diagnostics for the available development data, including PR-AUC, ROC-AUC, Brier score, calibration gaps, false-positive and false-negative rates, and small-group cautions. These are not legal fairness certification.

The temporal evaluation should repeat those measures on the untouched period and compare:
- event prevalence and sample/event counts;
- PR-AUC and ROC-AUC where both classes are present;
- Brier score, log loss, calibration gap and reliability bins;
- false-positive and false-negative counts/rates at a predeclared research threshold;
- selection/positive-prediction rates and uncertainty intervals;
- score and error-rate stability across calendar periods and segments.

Use the same frozen decision rule across groups for descriptive comparisons. Do not optimize separate group thresholds. Suppress or flag small/unstable groups; do not interpret undefined rates as zero. Differences are diagnostic signals, not evidence of discrimination or its absence.

## Explainability (SHAP)

SHAP is not currently part of the verified Phase 3/4 evidence pipeline. Add it only after the feature-time audit and temporal cohort are available. The analysis must:
- use the frozen model and a documented, representative background sample from development data only;
- report global importance and signed/local explanations on a held-out sample;
- verify that SHAP values reconcile to the model output for the selected explainer;
- group correlated/proxy features and document instability and attribution limitations;
- avoid treating SHAP values as causal effects or legally sufficient adverse-action reasons.

## Demographic and proxy-feature limitations

The dataset contains sensitive or sensitive-adjacent fields and potential proxies (including gender, age-related fields, education, income type, organization type, region and household-related attributes). Their presence does not establish lawful or appropriate use. The current subgroup audit is exploratory and does not establish legal fairness, representativeness, consent, or regulatory compliance. Do not remove or retain fields solely because a metric appears better. Record feature purpose, provenance, availability at decision time, proxy risk, subgroup impact and reviewer decision. Do not use the model for lending eligibility, pricing, adverse action or real customer decisions without appropriate legal, compliance, model-risk and data-governance review.

## Workflow and release gate

The Phase 4 reliability workflow can run automatically on changes to its code, tests, workflow or this protocol. It reruns nested development-only calibration/threshold validation and subgroup diagnostics and refreshes the frozen development scorer in private R2. It does **not** create a temporal holdout or SHAP report.

A temporal evaluation must remain blocked until a qualified data owner supplies the dated, fully matured cohort and its evidence manifest. Never fabricate dates from row order, identifiers, relative age/employment fields or file timestamps. Never describe Phase 3/4 stratified CV as temporal validation.
