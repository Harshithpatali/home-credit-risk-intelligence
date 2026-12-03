# Phase 1 — Data Cleaning and Transformation Policy (Proposed)

**Status:** Proposed for review. This document is a policy specification, not an execution record. No raw source rows or existing derived datasets are modified by this policy document.

## 1. Objectives and governing principles

The modelling target is `TARGET` in `application_train.csv`: estimate the probability of the dataset's defined payment-difficulty outcome at the application decision point. Do not describe the label as a verified future default or use model output as an automatic lending decision.

1. Preserve the original Kaggle source files in private Cloudflare R2 as immutable evidence.
2. Perform all cleaning and feature construction in versioned derived outputs. Never overwrite raw objects.
3. Record source object key, manifest size, SHA-256, audit run ID, code commit, row counts and output checksums for each derived release.
4. Prefer explicit, reversible transformations and missingness indicators over deleting records or applying blanket statistical rules.
5. Every one-to-many table must be reduced to the intended parent grain before joining to the applicant table.
6. Fit learned preprocessing, imputation, feature selection, dimensionality reduction and calibration only on the training fold; apply fitted transformations unchanged to validation and holdout data.
7. Keep a final labelled holdout untouched until model selection and threshold policy are frozen.

## 2. Table grain and relationship contract

| Source | Expected grain | Relationship / key | Planned use |
|---|---|---|---|
| `application_train.csv` | One row per labelled applicant | `SK_ID_CURR` unique | Development population and target |
| `application_test.csv` | One row per unlabelled applicant | `SK_ID_CURR` unique | Final unlabelled scoring only; never validation |
| `bureau.csv` | One row per external bureau credit | `SK_ID_BUREAU` unique; `SK_ID_CURR` links applicant | Aggregate credit-history features to applicant |
| `bureau_balance.csv` | One row per bureau credit-month | Candidate key `(SK_ID_BUREAU, MONTHS_BALANCE)` | First aggregate to bureau-credit grain, then join to bureau and aggregate to applicant |
| `previous_application.csv` | One row per previous Home Credit application | `SK_ID_PREV` unique; `SK_ID_CURR` links applicant | Aggregate previous-application features to applicant |
| `POS_CASH_balance.csv` | One row per previous application-month | Candidate key `(SK_ID_PREV, MONTHS_BALANCE)` | Aggregate to previous-application grain, then applicant |
| `credit_card_balance.csv` | One row per previous application-month | Candidate key `(SK_ID_PREV, MONTHS_BALANCE)` | Aggregate to previous-application grain, then applicant |
| `installments_payments.csv` | Payment-event / instalment-payment record; exact grain still under investigation | `SK_ID_PREV` links previous application; three-column schedule key is not unique | Preserve payment events; derive payment behaviour at previous-application then applicant grain |
| `HomeCredit_columns_description.csv` | Data dictionary | Table and column labels | Interpret fields; not model input |
| `sample_submission.csv` | Submission template | Applicant identifier | Output-format reference only |

**Join invariant:** after each aggregation, assert one row per intended parent key, unique applicant ID after the final joins, unchanged applicant row count, and no duplicate applicant IDs. Never join raw one-to-many history tables directly to the application table.

## 3. Confirmed source-quality findings

The initial full data-quality audit found zero exact full-row duplicates in all eight modelling tables. It found no duplicate or null values in the audited primary keys: applicant IDs in train/test, bureau credit IDs, and previous-application IDs.

The train and test applicant ID sets do not overlap. The target contains only the expected binary values. The observed train positive rate is approximately 8.07%.

The `DAYS_EMPLOYED = 365243` sentinel occurs in 55,374 training applicants (18.01%) and 9,274 test applicants (19.03%). Preserve the original field; in derived data create an explicit sentinel/employment-status indicator and a separate duration field with sentinel mapped to missing, subject to confirming dictionary semantics.

No automatic removal of exact or suspected duplicates is permitted based only on a candidate composite key.

## 4. Referential-integrity policy

The follow-up audit found zero orphan applicant references from `bureau` and `previous_application` when checked against the union of train and test applicants.

It found child keys absent from their proposed parent table:

| Child table | Parent | Distinct orphan keys | Child rows |
|---|---|---:|---:|
| `bureau_balance` | `bureau` | 43,041 | 3,120,184 |
| `POS_CASH_balance` | `previous_application` | 37,422 | 340,561 |
| `credit_card_balance` | `previous_application` | 11,372 | 1,082,816 |
| `installments_payments` | `previous_application` | 38,847 | 1,250,826 |

These are child-key and child-row counts, not applicant counts. They must not be interpreted as missing customers or as proof of corrupt source data.

**Policy pending relationship investigation:**
- Preserve all raw orphan child rows and their identifiers.
- Do not silently discard them or assign them to applicants.
- For a parent-based feature aggregation, only attach child records through a verified parent relationship. Orphan records cannot contribute to applicant-level features unless a valid alternative mapping is evidenced.
- Quantify the excluded child rows and keys in every derived feature release.
- Investigate identifier ranges, key overlap among sibling child tables, month coverage, and whether the Kaggle extract intentionally contains history without the corresponding parent row. Record the result before finalizing feature inclusion.
- Do not change source data or fabricate parent records to force referential integrity.

## 5. Instalment payment event policy

The candidate key `(SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER)` has 653,483 excess rows across 640,905 repeated-key groups. This is not a count of exact duplicate rows: the first audit found zero exact full-row duplicates.

A subsequent variation audit found that 640,238 repeated-key groups have multiple payment dates and 638,836 have multiple payment amounts; none of the groups have multiple scheduled instalment amounts across the inspected fields. This is consistent with multiple payment events against one scheduled instalment, but the event semantics must be confirmed before final aggregation.

Therefore:
- Never deduplicate instalment records using the three-column schedule key.
- Preserve `DAYS_ENTRY_PAYMENT`, `AMT_PAYMENT` and `AMT_INSTALMENT` at event level.
- Investigate null payment dates, zero/negative payments, multiple payments, overpayments, schedule revisions and timing relative to the application cutoff.
- Design separate measures for payment-event count, total paid, scheduled amount, payment shortfall/excess, and lateness only where their definitions are supported by the source semantics.
- Aggregate first to a well-defined previous-application grain, then to applicant grain.
- Test that aggregation does not double-count scheduled amounts when multiple payment events map to one schedule.

## 6. Missingness policy

Do not drop rows or columns solely because missingness is high.

- `previous_application.RATE_INTEREST_PRIMARY` and `RATE_INTEREST_PRIVILEGED` are each approximately 99.64% missing. Preserve in raw/curated source; exclude from the initial baseline feature set unless a documented cohort analysis and out-of-fold experiment demonstrate incremental value.
- `bureau.DAYS_ENDDATE_FACT` is approximately 36.92% missing. Its dictionary description says it applies only to closed credit. Treat structural missingness as a candidate, not a proven mechanism. Validate against credit status before deriving an open/closed indicator or missingness flag.
- Other high-missingness application fields require feature-level coverage, cohort and predictive-value analysis. Do not apply a blanket missingness threshold.
- Preserve missingness meaning in the analytical layer. Any imputation must be fitted inside the training pipeline/fold and applied consistently to validation/test.
- Missingness indicators may be evaluated, but should not be added indiscriminately.

## 7. Outliers, invalid values and sentinels

- Do not blanket winsorize or cap financial amounts. Extreme values may be valid lending behaviour.
- Validate numeric ranges against the data dictionary, units, business meaning and related fields.
- Correct or exclude a value only when a deterministic domain violation is evidenced; preserve the original field and log the rule and affected-row count.
- Treat known sentinels (including `DAYS_EMPLOYED=365243`) explicitly rather than as ordinary continuous values.
- Keep separate flags for invalid, sentinel and genuinely missing values where useful.
- Reassess distribution tails and domain checks after joins and aggregations.

## 8. Leakage and population controls

- Target is available only in `application_train`; never infer or synthesize labels for `application_test`.
- Establish the application decision-time cutoff for every historical feature. Exclude records that occur after that cutoff.
- Audit date offsets and dictionary semantics before using payment, credit-status or previous-application fields.
- Use stratified train/validation/final-holdout splits for the labelled population unless a defensible time-based design is supported by the source.
- Do not use the final holdout for feature decisions, tuning, calibration or threshold selection.
- Any dimensionality reduction, scaling, imputation, encoding, feature selection or calibration must be fitted only on the relevant training fold. LightGBM does not require blanket scaling.

## 9. Required tests before releasing cleaned/feature data

1. Raw object size and SHA-256 match the ingestion manifest.
2. Source row counts and column sets are recorded.
3. Applicant IDs are unique and non-null; train/test do not overlap.
4. Target is binary and present only in training data.
5. Aggregated history tables have unique parent keys before joins.
6. Final train/test applicant row counts and feature schemas are stable and aligned.
7. No join multiplies applicant rows.
8. Orphan keys/rows are counted, retained in raw, and handled according to the approved relationship policy.
9. Instalment event totals reconcile to source events; no deduplication by the non-unique schedule key.
10. Feature cutoff and leakage checks pass.
11. All learned transformations are train-fold-only.
12. Every derived release has a run ID, commit SHA, manifest, checksums, and audit report.

## 10. Approval gate

This policy remains **proposed** until the orphan-distribution and sibling-table-overlap investigation is reviewed and unresolved relationship semantics are recorded. After review, the policy should be approved before implementing the first cleaning/curation transformation. Raw R2 source files remain immutable throughout.
