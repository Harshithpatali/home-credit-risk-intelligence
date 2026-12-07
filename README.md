# Home Credit Risk Intelligence

A reproducible credit-risk modelling and decision-support research project built around the Home Credit Default Risk dataset. Data engineering, experiments and model artifacts are versioned in Cloudflare R2; the deployable Streamlit interface performs inference locally with a trusted model bundle stored in this repository.

## Current architecture

1. Kaggle ingestion, source audits and Parquet conversion.
2. Customer-level feature engineering and SQL-led exploratory analysis.
3. Leakage-aware LightGBM development, controlled tuning and repeated-fold robustness checks.
4. Cross-fitted calibration and model finalisation, with no independent external or point-in-time validation and no production promotion implied.
5. Streamlit Community Cloud dashboard with local Python inference. No FastAPI service or Render backend is required.

The Streamlit app is at `dashboard/app.py`. It loads the reviewed Phase 2F inference bundle from `artifacts/home_credit_inference_bundle.joblib` and uses the bundle's ordered 460-feature schema and declared sigmoid calibrator locally. It does not call R2 or an external prediction API when a user submits a score.

## Analytics dashboards

The Streamlit workbench includes three evidence-led analytics areas:

- **SQL EDA Dashboard:** DuckDB-generated training/test row counts, target prevalence, feature missingness, numeric target-conditioned standardized mean differences, and categorical default-rate profiles.
- **Python Data Cleaning & Quality:** raw-table row/column profiles, missingness and numeric distribution diagnostics, exact/key duplicate checks, sentinel candidates, domain-rule violations, foreign-key orphan counts, and source-integrity checks. The dashboard displays audit evidence and the reviewed cleaning policy; it does not silently mutate raw source records.
- **Model Metrics & Graphs:** Phase 2F repeated-CV candidate metrics, paired metric deltas, the PR-AUC confidence interval, and cross-fitted raw/sigmoid/isotonic calibration comparisons.

The dashboards read compact, reviewed snapshots under `artifacts/analytics/`. They do not download the full raw dataset into Streamlit. To refresh the evidence:

1. Run **Phase 1 - Full Data Quality Audit**.
2. Run **SQL EDA and Risk Profiling**.
3. Run **Publish EDA and data-quality dashboard snapshots**.

The SQL EDA workflow supports manual dispatch. Snapshot publishing verifies object sizes and validates JSON before committing the evidence to `main`. Model performance charts are based on the Phase 2F development-pool repeated-CV report; they are not independent external validation. Missing snapshots are reported as pending rather than replaced with fabricated values.

## Phase 2E — capacity and model investigation

Phase 2E adds matched-fold development-only comparisons for the frozen `reg_lambda=10` LightGBM candidate, a regularized logistic-regression benchmark, feature-family ablations, a small set of application-level ratio interactions (only when source fields exist), top-capacity precision/recall/lift, and descriptive subgroup diagnostics.

Capacity points are 1%, 2%, 5%, 10% and 20% of applicants ranked by score. These answer an operational question: how many observed positive cases would be captured if a review team could inspect only the highest-scored share? They do not define a lending cutoff.

Feature-family ablations are heuristic: matched columns are listed in the report so reviewers can verify the family mapping before interpreting results. Ablation differences are predictive associations, not causal feature effects.

**Important inference limitation:** the feature-engineering report explicitly sets `point_in_time_status: not_proven` and `external_evaluation_eligible: false`. Historical-table aggregates are not yet proven to be restricted to information available at each application decision time. A true temporal validation therefore remains unavailable until point-in-time feature construction and a dated, matured-outcome evaluation are completed. The prior Phase 1 random holdout has already been inspected and must not be described as untouched.

Phase 2E outputs are written to private R2:
- `phase2/evaluation/latest/phase2e_report.json`
- `phase2/evaluation/latest/capacity_metrics.parquet`
- `phase2/evaluation/latest/segment_metrics.parquet`

The evaluation workflow is manually runnable from GitHub Actions: **Home Credit — Phase 2E Capacity and Feature Evaluation**.

## Model-development evidence

- Phase 2B compared controlled LightGBM configurations using matched stratified folds on the original development pool.
- Phase 2C compared the frozen baseline and `reg_lambda=10` using 5 repeats × 3 stratified folds. The candidate passed the predeclared development robustness rules and is labelled a robust development candidate only.
- Phase 2D evaluates sigmoid and isotonic calibration using applicant-level cross-fitting and reports threshold/cost sensitivity for illustrative false-negative:false-positive cost ratios.
- The Phase 1 prior holdout and Kaggle test labels are excluded from Phase 2 development experiments. Repeated OOF metrics are not an independent external test.
- Threshold cost curves are exploratory policy sensitivities, not approved lending policy or unbiased operating-point estimates.

Do not describe the candidate as production-approved. The dashboard displays the calibration state from the trusted bundle and must not present a lending decision.

## Batch scoring behavior

- The Batch scoring table contains **every applicant from the current upload**, sorted by predicted probability from highest to lowest. There are no separate group tables whose built-in CSV download can accidentally export only a subset.
- The dedicated **Download ALL N scored applicants (CSV)** action exports every row with numeric probability values; its row count matches the displayed batch.
- Each result has an absolute probability band (Low <20%, Medium 20%–<50%, High ≥50%) and a relative ranking group (lower, middle or upper third within that upload). The absolute cutoffs are illustrative display bands, not validated operating thresholds; relative groups are not absolute risk levels.
- The model does not estimate applicant-level uncertainty or confidence intervals. A former `max(p, 1-p)` field was removed because it is not a confidence measure.
- The upload must contain all 460 expected feature columns. Missing feature columns and unexpected columns are rejected; null values inside an existing feature column are allowed and handled by the fitted model preprocessing. `SK_ID_CURR` must be present, non-null and unique when supplied.
- The scoring output never includes the observed `TARGET` or a predicted 0/1 class label. The CSV contains customer ID, predicted probability, absolute probability band and relative batch group.

## Deploy to Streamlit Community Cloud

1. Create a Streamlit app from this GitHub repository.
2. Set **Main file path** to `dashboard/app.py`.
3. The app-specific dependencies are in `dashboard/requirements.txt` (beside the app entrypoint). If Streamlit Community Cloud uses the repository-root dependency file for your app, its root `requirements.txt` is also compatible.
4. Deploy. Until the audited inference bundle is committed, the app displays a **Model bundle pending** message. This is intentional; the interface can be deployed while model validation finishes.
5. After the final trusted bundle is committed, Streamlit loads it locally and supports single-applicant JSON scoring and CSV batch scoring (up to 5,000 rows per upload).

No R2 credentials or API URL are needed in Streamlit secrets for local inference.

## Inference bundle contract

The current Streamlit app loads one trusted file: `artifacts/home_credit_inference_bundle.joblib`. The bundle is a dictionary containing the fitted model, the ordered `feature_columns`, `feature_count`, `ratio_features`, candidate/model version metadata, and the declared calibration method. When `calibration_method` is `sigmoid`, the bundle must also contain its fitted `calibrator`. The accompanying `artifacts/phase2f_finalisation_report.json` contains the development and calibration evidence.

The bundle's 460 feature names and order must match the fitted model schema. Batch scoring rejects unexpected columns and missing required feature columns rather than silently filling absent schema fields with nulls. The single-applicant JSON form can accept omitted keys, but reports the omitted count and warns when a large share of feature values is null. Genuine null values inside correctly named columns are passed to the fitted preprocessing pipeline. The app reports calibrated predicted probabilities, absolute display bands and within-upload relative thirds. It does not fabricate a confidence score or confidence interval. These bands are not lending thresholds or policy decisions.

The inference utility selects the probability for class label `1` explicitly, applies the declared sigmoid calibrator, and validates output shape and probability range. Only load joblib files generated by this project's trusted workflow. Joblib/pickle artifacts can execute code during loading; never load user-uploaded model files.


## Data and artifact storage

The Cloudflare R2 bucket must remain private. It stores raw and processed datasets, experiment outputs, reports and archived training artifacts. The Streamlit app does not need R2 access at inference time.

GitHub stores source code, documentation and the small, reviewed inference bundle intended for the Streamlit app. Check the final model bundle size before committing it; do not push a file above GitHub's 100 MB hard limit. Keep credentials, raw datasets, applicant records and temporary experiment files out of Git.

## GitHub Actions

- **CI** runs compile checks and unit tests on relevant source changes.
- **Phase 2 LightGBM Diagnostics** runs controlled development-pool experiments and writes versioned artifacts to private R2.
- **Phase 2C robustness** validates paired repeated-fold performance and writes OOF and segment artifacts to R2.
- **Phase 2D calibration** audits cross-fitted sigmoid/isotonic calibration and exploratory threshold sensitivity. Its completion does not automatically promote a model.

Check each Actions run's conclusion and R2 upload verification. A skipped or in-progress workflow is not a successful model run.

## Phase 5 — temporal evaluation and responsible-use gate

See [`docs/PHASE5_TEMPORAL_EVALUATION_AND_RESPONSIBLE_USE.md`](docs/PHASE5_TEMPORAL_EVALUATION_AND_RESPONSIBLE_USE.md) for the predeclared temporal split, outcome-maturity, calibration-transfer, subgroup stability, SHAP and proxy-feature governance protocol. **Temporal evaluation remains blocked**: the 2018 source does not provide a verified application timestamp, its historical aggregates are not proven point-in-time safe, and no compatible independent matured cohort is currently approved. Phase 3/4 remain development-only stratified validation; they must not be described as temporal or independent external validation. The Phase 4 workflow refreshes nested development-only evidence and the frozen development scorer, not a temporal holdout.

## Interpretation and responsible-use limitations

This is a portfolio research demonstration, not a production credit-underwriting system. Historical competition data does not establish future performance, fairness, regulatory compliance or causal effects. Model probabilities may be uncalibrated unless a validated calibrator is included in the bundle. Threshold sensitivity is not a lending policy. Feature importance is not causal and is not a legally sufficient adverse-action reason. Do not use these outputs to make real lending, eligibility or pricing decisions.
