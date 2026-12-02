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

## Current validation design

- One stratified 80/20 development/validation split, random seed 42.
- Model selection uses validation PR-AUC as the primary metric and ROC-AUC as the secondary metric.
- Logistic Regression uses class weighting and sparse-compatible preprocessing.
- LightGBM uses class weighting and regularization.
- Numeric values: median imputation, missingness indicators and sparse-compatible scaling.
- Categorical values: most-frequent imputation and one-hot encoding with infrequent-category grouping.
- Imputers, scalers and encoders are fitted on development training data only.
- Decision threshold is selected on validation to maximize F1 over a threshold grid.
- Selected model is refitted on all labelled training customers after validation model selection.
- The Kaggle test set has no labels; its scores are predictions, not measured test performance.

A single holdout is an initial benchmark, not a final statistical guarantee. Follow-up work should include repeated stratified cross-validation, subgroup stability, calibration analysis, confidence intervals and cost-sensitive threshold analysis before any real credit decision use.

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

## GitHub Actions sequence

- `Statistical Investigation and Parquet Processing` runs on push to main.
- `R2 Verification and Feature Engineering` runs on push to main.
- `SQL EDA and Risk Profiling` runs after successful feature engineering.
- `Model Benchmark and Risk Scoring` runs after successful SQL EDA.
- `CI` runs unit tests and compile checks on pushes and pull requests.

Because workflow_run events are asynchronous, check each run's conclusion in Actions. A green upstream workflow does not imply downstream modelling has completed.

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
