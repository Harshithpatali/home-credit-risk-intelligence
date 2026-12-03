# Notebook feature reconciliation

## Source inspected

The research notebook `homecredit-risklab.ipynb` contains useful application-level feature engineering and a historical aggregation section. Its saved outputs are exploratory artifacts and are not accepted as validated feature lineage.

## Historical aggregation audit

The notebook's bureau-balance path is structurally correct:

1. Aggregate `bureau_balance` by `SK_ID_BUREAU`.
2. Join that result to `bureau`.
3. Aggregate the joined bureau records by `SK_ID_CURR`.

The notebook's POS/CASH, credit-card and instalment sections are not valid for the audited source schemas. They call the generic aggregation function with `group_key="SK_ID_CURR"` and only exclude `SK_ID_PREV`. The audited raw schemas instead identify these child records by `SK_ID_PREV`; they do not provide a verified applicant key in the child tables. The saved notebook shapes therefore cannot establish that the code ran against the current audited source files. Do not reuse those saved aggregates or infer an applicant mapping.

The repository's `scripts/feature_engineering.py` already implements the required parent attribution:

- POS/CASH, credit-card and instalment rows are inner-joined to `previous_application` by `SK_ID_PREV`, exposing the verified `SK_ID_CURR`.
- Bureau-balance rows are inner-joined to `bureau` by `SK_ID_BUREAU`, exposing the verified `SK_ID_CURR`.
- Each mapped source is then aggregated at applicant grain.
- Orphan child rows remain in raw source data and are excluded from applicant attribution; counts are recorded in the feature manifest.

This conforms to the approved Phase 1 cleaning policy. It preserves the known orphan exclusions and does not invent parent/applicant identifiers.

## Notebook application features

The notebook creates these application-level variables:

- `CREDIT_INCOME_RATIO`
- `ANNUITY_INCOME_RATIO`
- `CREDIT_ANNUITY_RATIO`
- `GOODS_CREDIT_RATIO`
- `AGE_YEARS`
- `EMPLOYMENT_YEARS`
- `EXT_SOURCE_MEAN`
- `EXT_SOURCE_STD`
- `INCOME_PER_PERSON`

The matched-fold comparison script reproduces these definitions, but treats `DAYS_EMPLOYED=365243` as the documented sentinel: `EMPLOYMENT_YEARS` becomes missing for that value and an explicit `EMPLOYMENT_SENTINEL_FLAG` is added. It does not overwrite the source field.

## Comparison protocol

Run `scripts/phase2_notebook_feature_comparison.py` after the Phase 2 diagnostics. It compares:

1. The current applicant-level feature set from `features/latest`.
2. The same rows with the notebook-derived application features added.

Both variants use the same three stratified folds, identical row indices, the same LightGBM parameters and the same fold-local preprocessing. It reports fold and pooled OOF PR-AUC, ROC-AUC, Brier score and log loss, plus metric deltas. It writes a versioned JSON report and OOF prediction file to R2 under `phase2/feature_comparison/`.

This is a development comparison, not an independent test. It does not touch the previously inspected Phase 1 holdout or use unlabelled Kaggle test labels. A feature set should not be promoted solely on a small OOF metric difference; inspect fold consistency, calibration and subgroup effects before adoption.
