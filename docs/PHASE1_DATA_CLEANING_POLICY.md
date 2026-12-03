# Phase 1 — Data Cleaning and Transformation Policy

**Status:** Reviewed against the completed Phase 1 audit. The principles below are accepted as the project policy; transformations remain controlled and versioned. Raw source data is immutable.

## 1. Objective and governing rules

The target is `TARGET` in `application_train.csv`: estimate the probability of the dataset-defined payment-difficulty outcome at the application decision point. This is not a verified future-default label and model output is not an automatic lending decision.

1. Preserve the original Kaggle source objects in private R2. Never overwrite raw files.
2. Create derived/curated outputs under versioned prefixes, with source manifest, run ID, commit SHA, row counts and checksums.
3. Never delete source rows as a generic "cleaning" step. Exclusions from applicant-level features must be explainable and counted.
4. Resolve one-to-many relationships at their verified parent grain before applicant joins.
5. Fit any data-dependent filter, imputer, encoder, feature selector or calibrator only on training data within the relevant validation protocol.
6. Keep the final labelled holdout sealed until all model choices, calibration and operating threshold are frozen.

## 2. Confirmed relationship evidence and decisions

### Applicant-level parent relationships

The corrected reconciliation checked `bureau.SK_ID_CURR` and `previous_application.SK_ID_CURR` against the union of `application_train` and `application_test`. Both have zero orphan keys and zero orphan rows. Continue using `SK_ID_CURR` as the applicant key.

### Child-to-parent orphan relationships

| Child | Parent | Distinct unmatched child keys | Unmatched child rows | Decision for applicant features |
|---|---|---:|---:|---|
| `bureau_balance` | `bureau` | 43,041 | 3,120,184 | Keep raw; exclude from applicant aggregates unless a verified bureau mapping is found |
| `POS_CASH_balance` | `previous_application` | 37,422 | 340,561 | Keep raw; exclude from applicant aggregates without a parent mapping |
| `credit_card_balance` | `previous_application` | 11,372 | 1,082,816 | Keep raw; exclude from applicant aggregates without a parent mapping |
| `installments_payments` | `previous_application` | 38,847 | 1,250,826 | Keep raw; exclude from applicant aggregates without a parent mapping |

These counts refer to credit/application identifiers and child records, not applicants. Orphan key ranges lie within the ranges of their parent identifiers, so range checks do not establish a missing row mechanism. Orphan sets overlap across instalments and POS/CASH (28,647 keys) and instalments and credit-card history (10,195 keys), while POS/CASH and credit-card orphan sets have zero shared keys. The overlap indicates some shared previous-application IDs appear in more than one child source, but does not establish why the parent row is absent.

**Approved feature-path rule:** child rows may be attributed to applicants only through the relevant parent table. The existing feature builder uses inner joins for this mapping, so unparented child events do not enter applicant features. Keep that behaviour. Do not synthesize parent rows, infer applicant IDs from numeric ranges, or silently reassign orphan records. Record unmatched key and row counts per source/run in feature manifests. Keep raw orphan exports and audit reports for reproducibility.

**Remaining data-lineage limitation:** the available audit cannot establish whether unmatched parents were intentionally omitted by the competition extract, caused by source-version differences, or caused by another upstream process. Do not claim the cause is known. A separate source-provenance investigation is required before any attempt to recover them.

### Composite keys and instalment events

- `bureau_balance`: (`SK_ID_BUREAU`, `MONTHS_BALANCE`) unique; 27,299,925 rows, no null key components.
- `POS_CASH_balance`: (`SK_ID_PREV`, `MONTHS_BALANCE`) unique; 10,001,358 rows, no null key components.
- `credit_card_balance`: (`SK_ID_PREV`, `MONTHS_BALANCE`) unique; 3,840,312 rows, no null key components.
- `installments_payments`: candidate schedule key (`SK_ID_PREV`, `NUM_INSTALMENT_VERSION`, `NUM_INSTALMENT_NUMBER`) has 640,905 repeated groups and 653,483 excess rows. This does not represent exact full-row duplicates. In the repeated groups, 640,238 have multiple payment dates and 638,836 have multiple payment amounts; zero have multiple scheduled amounts across the inspected fields.

**Decision:** never deduplicate instalment records on the three-column schedule key. Preserve event rows. Aggregate paid amounts at event level, and avoid summing scheduled amounts repeatedly when multiple events map to a single schedule. A schedule-level aggregation must be separately defined and reconciled before applicant aggregation.

## 3. Duplicates, missingness and sentinels

### Exact duplicates
The full-row audit found zero exact duplicate rows in all eight modelling tables. No blanket deduplication is required. Re-run this check for every source refresh.

### Missingness
- Keep `previous_application.RATE_INTEREST_PRIMARY` and `RATE_INTEREST_PRIVILEGED` in source/curated tables; each is 99.643698% missing. Exclude from the initial LightGBM feature baseline (or retain only after a cohort-coverage and incremental out-of-fold test supports them).
- `bureau.DAYS_ENDDATE_FACT` is 36.916958% missing. The data dictionary says it applies only to closed credit. Treat this as a structural-missingness hypothesis, not a proven classification. Keep nulls and avoid blanket imputation or deriving an open/closed indicator until status-cohort validation is implemented.
- For all other fields, do not apply a single global missingness cutoff. Keep missing values and evaluate coverage, semantic eligibility and incremental validation value.
- Numeric imputation and missingness indicators are learned inside each training fold. Avoid adding missingness indicators indiscriminately.

### Sentinel and value ranges
- `DAYS_EMPLOYED=365243`: 55,374 train rows (18.007161%) and 9,274 test rows (19.025931%). Preserve the original value. In a derived modelling field, after confirming dictionary meaning, convert sentinel to missing and retain a separate employment-sentinel flag.
- Do not blanket-cap financial or behavioural tails. Correct/exclude only deterministic domain violations supported by field definitions and cross-field checks. Log each rule and affected row count.
- Keep true missing, documented sentinel and invalid values distinct where the semantics support the distinction.

## 4. Feature construction and leakage rules

1. Aggregate bureau balance to bureau-credit grain, join to `bureau`, then aggregate to applicant.
2. Aggregate POS/CASH, credit-card and instalment events to previous-application grain, join through `previous_application`, then aggregate to applicant. A direct history-to-applicant join is prohibited.
3. After final joins, assert one row per `SK_ID_CURR`, unchanged applicant row count, and identical train/test feature schema. `TARGET` appears only in labelled train.
4. Define the application-time cut-off for every historical variable. Audit all event dates/offsets before using future-sensitive features.
5. Never use Kaggle `application_test` for model evaluation; it has no labels.
6. Use stratified development folds and an untouched labelled final holdout. Fit filtering, imputation, encoding, feature selection and calibration without holdout access.
7. LightGBM does not require blanket scaling. PCA/SVD and dimensionality reduction are not default cleaning steps; only run them as isolated, fold-fitted experiments if evidence suggests benefit.
8. Class weighting/resampling is experimental. Compare unweighted and weighted LightGBM using identical folds and report PR-AUC, ROC-AUC, Brier/log-loss and precision-recall operating points. Do not let weighting silently redefine the probability scale.
9. Calibration must use a dedicated calibration partition or out-of-fold predictions, not the final holdout. Select an operating threshold separately from model training and describe it as an analytical threshold, not lending policy.

## 5. Feature-quality experiment policy

Pre-registered feature filters are diagnostic comparisons, not irreversible data deletion:
- baseline: retain all non-constant input columns;
- very-high-missingness sensitivity: drop only columns with at least 99.5% missingness, fit using training fold only;
- low-information sensitivity: drop constants and columns with at least 98% missingness and at most three observed levels, fit using training fold only.

Report removed feature names/counts and compare cross-validation performance. Do not adopt a filter unless it improves repeatable validation performance without unacceptable calibration or subgroup degradation. The 99.5% and 98% cutoffs are experiment settings, not universal data-quality laws.

## 6. Required release checks

- Raw manifest size and SHA-256 verification.
- Row counts, schema and exact-duplicate audit.
- Applicant unique/non-null keys and train/test disjointness.
- Foreign-key orphan counts and child-key profiles.
- Composite key and instalment event reconciliation.
- Every history aggregate unique at its declared parent grain.
- Final applicant counts preserved; no join multiplication.
- Target binary and absent from test features.
- Feature cutoff/leakage checks documented.
- All learned preprocessing and feature filters train-fold-only.
- Model selection, calibration and threshold do not access final holdout.
- Versioned R2 artifact, source/code lineage, checksums and report.

## 7. Approval and implementation boundary

This reviewed policy governs the next modelling/feature release. It does **not** authorize modification of raw source objects or deletion of orphan records. The next implementation step is to add auditable orphan-exclusion counts to the feature manifest, then execute the LightGBM experiment workflow. Any semantic transformation of source fields beyond fold-local modelling preprocessing requires a documented rule and separate tests.
