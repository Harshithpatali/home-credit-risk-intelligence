# Home Credit Risk Intelligence

A reproducible credit-risk modelling and decision-support research project built around the Home Credit Default Risk dataset. Data engineering, experiments and model artifacts are versioned in Cloudflare R2; the deployable Streamlit interface performs inference locally with a trusted model bundle stored in this repository.

## Current architecture

1. Kaggle ingestion, source audits and Parquet conversion.
2. Customer-level feature engineering and SQL-led exploratory analysis.
3. Leakage-aware LightGBM development, controlled tuning and repeated-fold robustness checks.
4. Calibration and decision-threshold audit (Phase 2D currently runs independently; no production promotion is implied).
5. Streamlit Community Cloud dashboard with local Python inference. No FastAPI service or Render backend is required.

The Streamlit app is at `dashboard/app.py`. It loads a fitted preprocessing + LightGBM pipeline from `artifacts/model.joblib`, reads its ordered feature schema from `artifacts/model_manifest.json`, and caches the model in the Streamlit process. It does not call R2 or an external prediction API when a user submits a score.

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

The current Home Credit application feature table does not establish an application-time/outcome-maturity timeline in the pipeline contract. A true temporal validation therefore remains unavailable until a dated, point-in-time cohort with matured outcomes is supplied. The prior Phase 1 random holdout has already been inspected and must not be described as untouched.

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

Do not describe the candidate as production-approved. The dashboard must display the calibration state from the manifest and must not present a lending decision.

## Deploy to Streamlit Community Cloud

1. Create a Streamlit app from this GitHub repository.
2. Set **Main file path** to `dashboard/app.py`.
3. The app-specific dependencies are in `dashboard/requirements.txt` (beside the app entrypoint). If Streamlit Community Cloud uses the repository-root dependency file for your app, its root `requirements.txt` is also compatible.
4. Deploy. Until the audited inference bundle is committed, the app displays a **Model bundle pending** message. This is intentional; the interface can be deployed while model validation finishes.
5. After the final trusted bundle is committed, Streamlit loads it locally and supports single-applicant JSON scoring and CSV batch scoring (up to 5,000 rows per upload).

No R2 credentials or API URL are needed in Streamlit secrets for local inference.

## Inference bundle contract

Place the following files under `artifacts/` only after the final model and calibration procedure have been reviewed:

- `model.joblib`: fitted preprocessing + LightGBM pipeline.
- `model_manifest.json`: at minimum, `model_name`, `model_version`, ordered `feature_columns`, `calibration_status`, `threshold_status`, and source artifact metadata.
- `model_report.json`: validation metrics, calibration evidence and limitations.
- Optional `calibration.joblib`: a separately fitted calibrator, only when its fitting protocol is validated and the manifest declares `calibration_status: "cross_fitted_calibrator_attached"` and `calibrator_file: "calibration.joblib"`.

The manifest feature order must match the fitted pipeline's training schema. The app rejects unexpected feature columns, supplies omitted expected columns as null for the pipeline's fitted imputers, and warns when columns are omitted. A raw, uncalibrated score is labelled as such. No decision threshold is shown unless explicitly declared in a later reviewed manifest.

Only load joblib files generated by this project's trusted workflow. Joblib/pickle artifacts can execute code during loading; never load user-uploaded model files.

## Data and artifact storage

The Cloudflare R2 bucket must remain private. It stores raw and processed datasets, experiment outputs, reports and archived training artifacts. The Streamlit app does not need R2 access at inference time.

GitHub stores source code, documentation and the small, reviewed inference bundle intended for the Streamlit app. Check the final model bundle size before committing it; do not push a file above GitHub's 100 MB hard limit. Keep credentials, raw datasets, applicant records and temporary experiment files out of Git.

## GitHub Actions

- **CI** runs compile checks and unit tests on relevant source changes.
- **Phase 2 LightGBM Diagnostics** runs controlled development-pool experiments and writes versioned artifacts to private R2.
- **Phase 2C robustness** validates paired repeated-fold performance and writes OOF and segment artifacts to R2.
- **Phase 2D calibration** audits cross-fitted sigmoid/isotonic calibration and exploratory threshold sensitivity. Its completion does not automatically promote a model.

Check each Actions run's conclusion and R2 upload verification. A skipped or in-progress workflow is not a successful model run.

## Interpretation and responsible-use limitations

This is a portfolio research demonstration, not a production credit-underwriting system. Historical competition data does not establish future performance, fairness, regulatory compliance or causal effects. Model probabilities may be uncalibrated unless a validated calibrator is included in the bundle. Threshold sensitivity is not a lending policy. Feature importance is not causal and is not a legally sufficient adverse-action reason. Do not use these outputs to make real lending, eligibility or pricing decisions.
