# Home Credit Risk Intelligence — modelling and deployment

## What is implemented

This repository builds a customer-level credit-risk research pipeline over the Home Credit Default Risk dataset. Original and processed datasets remain in a private Cloudflare R2 bucket; only source code, tests and documentation are stored in GitHub.

### Pipeline

1. Kaggle ingestion → immutable raw CSVs in R2 with SHA-256 manifest.
2. Source audit and Parquet conversion → schema, null, sentinel and relationship reports.
3. Customer-level feature engineering → history tables mapped to customer IDs and aggregated before joins.
4. SQL-led EDA → missingness, target-conditioned numeric summaries and low-cardinality categorical risk profiles.
5. Model benchmark → stratified validation, train-only preprocessing, Logistic Regression baseline and LightGBM.
6. R2 artifacts → selected model, validation report and unlabeled test-set risk scores.
7. FastAPI scoring service → individual and batch inference.
8. Streamlit dashboard → validation evidence, individual scoring and batch scoring.

## Validation and model-selection protocol

LightGBM is the only active final model family. The original labelled split is stratified with seed 42: 80% development pool and 20% holdout. The development pool is split again into 80% model-development and 20% calibration data, giving approximately 64% / 16% / 20% of labelled rows.

- Three-fold stratified CV on the model-development partition compares feature-quality policies and unweighted versus class-weighted LightGBM.
- Median imputation and numeric missingness indicators are fitted inside each fold. Categorical variables use most-frequent imputation and one-hot encoding with infrequent-category grouping. All-empty columns are retained safely. No blanket scaling is applied.
- LightGBM row subsampling is active (`subsample_freq=1`); feature subsampling and regularization are recorded.
- A sigmoid calibrator is fitted on the separate calibration partition. Raw and calibrated operating thresholds are selected separately on that calibration partition.
- The original 20% holdout is evaluated once after model/calibration choices are frozen. The Kaggle test set is unlabelled and is used only for scoring.
- Phase 2 diagnostic experiments reproduce the original seed-42 80/20 split and keep the prior holdout out of their OOF folds and configuration selection. The prior holdout has already been evaluated in Phase 1, so it is not claimed as a fresh independent test in Phase 2.
- Phase 2 compares controlled LightGBM parameter configurations and notebook-derived application features using identical stratified folds. PR-AUC is primary; ROC-AUC, Brier score and log loss are secondary. Threshold, calibration, subgroup and error analyses are development diagnostics, not lending policy.

The holdout is a single benchmark, not a guarantee of future performance. The labelled dataset is a historical competition extract; temporal generalization, calibration stability and fairness require further validation. No Kaggle leaderboard score is claimed unless a score is explicitly reported from Kaggle.

## R2 object layout

| Prefix | Purpose |
|---|---|
| `raw/` | Original Kaggle CSVs |
| `metadata/` | Ingestion manifest |
| `processed/` | Source Parquet and integrity reports |
| `features/` | Customer-level train/test features |
| `analysis/` | SQL EDA reports |
| `models/runs/<run-id>/` | Versioned model and report |
| `models/latest/` | Current model and report |
| `predictions/runs/<run-id>/` | Versioned unlabeled test predictions |
| `predictions/latest/` | Current test risk scores |

The R2 bucket must remain private. Do not commit datasets, model binaries, access keys or API tokens to GitHub.

## GitHub Actions workflows

- **CI** runs compile checks and unit tests on code changes.
- **Phase 2 LightGBM Diagnostics** runs when its modelling scripts, tests, workflow or requirements change. It executes OOF diagnostics and the matched notebook-feature comparison, then writes versioned artifacts to private R2.
- **End-to-End LightGBM Pipeline** requires a manual `workflow_dispatch` with `approve_data_processing=true`. A push-triggered event does not run its job because the approval condition is intentionally restricted to manual dispatch.
- The end-to-end pipeline runs source audits, parent-key-safe feature engineering, SQL EDA and the Phase 1 LightGBM validation/calibration workflow. It does not automatically deploy FastAPI or Streamlit.

Check each Actions run's conclusion and R2 artifact verification; a skipped/manual workflow is not a successful model run.

## Deploy FastAPI to Render

The repository includes `render.yaml` and a `Procfile`. Create a Render Web Service from this repository, choose the Python runtime, and configure:

- `R2_BUCKET` = `home-credit-risk-data`
- `R2_ENDPOINT_URL` = your account's R2 S3 endpoint
- `AWS_ACCESS_KEY_ID` = bucket-scoped R2 access key
- `AWS_SECRET_ACCESS_KEY` = matching secret
- `MODEL_R2_KEY` = `models/latest/model.joblib`
- `MODEL_REPORT_R2_KEY` = `models/latest/model_report.json`

Never put secrets in the repository or Streamlit source. The service downloads the model from private R2 during startup. Free instances may sleep and cold-start; model download and loading time depends on artifact size.

Health endpoint: `GET /health`

Metadata endpoint: `GET /metadata`

Single prediction: `POST /predict` with `{"features": {"AMT_CREDIT": 100000}}`. You may supply only the features you know; omitted features are treated as missing and passed through the fitted imputers. The API ignores `SK_ID_CURR` and extra fields.

Batch prediction: `POST /predict/batch` with `{"records": [{...}, {...}]}` (maximum 500 rows per request).

## Deploy Streamlit to Streamlit Community Cloud

1. Create a Streamlit app from this repository.
2. Set the main file path to `dashboard/app.py`.
3. Add `API_URL` to Streamlit secrets or app environment variables, pointing to the Render service base URL.
4. Deploy and verify the health indicator, validation metrics and scoring tabs.

## Interpretation and responsible-use limitations

This is a portfolio research project, not a production credit underwriting system. Model probabilities are not automatically calibrated probabilities of default. The threshold is selected to maximize F1, not to optimize lender economics or satisfy policy constraints. Global feature importance is not causal and is not an adverse-action reason code. The dataset may encode historical biases; no fairness or legal compliance claim is made. Do not use these outputs to make real lending, eligibility or pricing decisions.

## Reproducibility and audit trail

Each modelling run records its UTC run ID, data dimensions, feature counts, split seed, preprocessing policy, both validation metric sets, selected model, threshold, feature importance and R2 artifact hashes. Raw data and model artifacts remain in R2. The Git commit SHA and Actions run provide the code/workflow audit trail.

## Remaining production-grade extensions

- Repeated stratified CV and bootstrap confidence intervals.
- Calibration curves, Brier decomposition and calibration methods fitted without holdout leakage.
- Segment-level recall/precision, stability and error analysis.
- Expected-cost analysis with explicitly documented business assumptions.
- SHAP local/global explanations with stability checks and clear non-causal language.
- Authentication, rate limiting, structured request logging and PII controls for any public API.
- Model monitoring, drift detection, retraining policy and artifact rollback.

## Phase 5 — Decision-policy research

The isolated branch `phase5/decision-policy-research` adds a capacity-constrained human-review sensitivity analysis using Phase 4 nested out-of-fold risk-decile and subgroup artifacts. It compares top-risk review queues at 10%, 20%, 30% and 50% capacity, separately by CV repeat. It does not retrain LightGBM, recalibrate, alter the frozen threshold, or approve a lending policy.

See [Phase 5 decision-policy and external-validation protocol](docs/PHASE5_DECISION_POLICY_AND_EXTERNAL_VALIDATION.md). The Phase 4 external-evaluation gate remains blocked until a new labelled cohort satisfies target, maturity, feature-lineage and independence requirements.
