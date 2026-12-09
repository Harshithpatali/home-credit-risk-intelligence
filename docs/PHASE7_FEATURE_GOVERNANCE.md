# Phase 7 — Feature governance and R2 retention

## Current release decision

The active scorer is the Phase 6 application-only LightGBM bundle with 125 input features. It is a portfolio demonstration and is not approved for lending decisions.

The Home Credit source does not provide a verified per-application decision timestamp. Therefore, no field is declared point-in-time verified solely because it appears in the application table. The complete active feature list is recorded in [FEATURE_AVAILABILITY_REGISTER.csv](FEATURE_AVAILABILITY_REGISTER.csv); every row remains `NOT_VERIFIED` until supported by source-level timing evidence.

## Required evidence before changing a feature status

- Application capture timestamp or a source-system record proving the field existed before the credit decision.
- For external scores: provider, score-generation timestamp, refresh cadence and the exact value available at decision time.
- For derived ratios: evidence for both source fields and a reproducible formula.
- For sentinel-derived indicators: documented source semantics and deterministic preprocessing parity.
- Reviewer, review date and evidence reference.

Do not convert an unknown status into an approval. Historical aggregate features remain excluded from the active scorer until their underlying records can be reconstructed as-of the application decision timestamp.

## Validation gates that remain open

1. Independent, fully matured labelled cohort with a compatible target definition.
2. Temporal validation using verified decision timestamps.
3. Calibration slope/intercept, reliability plots and Brier skill against prevalence on a genuinely held-out cohort.
4. Subgroup and intersectional fairness analysis with uncertainty intervals.
5. Population drift and out-of-distribution monitoring.
6. Analyst-facing explanations that distinguish model contributions from causal effects.

These gates cannot be truthfully marked complete from the current Kaggle files or synthetic inference fixtures. Further tuning on the same development pool does not resolve them.

## R2 retention policy

The bucket keeps only:
- `raw/**` and `metadata/ingestion_manifest.json` as immutable source material.
- Current `processed/**` outputs and `processed/latest/reports/**` for reproducible feature engineering.
- `features/latest/**` for future research and the current feature manifest.
- `analysis/latest/**`, `audit/latest/**`, and Phase 1 latest audit evidence.
- `phase3/validation/latest/**` as the current Phase 3 outputs consumed by Phase 4.
- `phase4/frozen/latest/**` as the frozen scorer, development refit model and manifest required by future external evaluation.
- `phase4/reliability/latest/**` as the current Phase 4 reliability report.
- `phase6/clean-application-benchmark/latest/**` as the active scorer and benchmark evidence.

Historical run directories, superseded Phase 2–5 outputs, old models and old prediction exports are not retained in R2. Reproducible scripts, tests and methodological documentation remain in Git.

Use `python scripts/prune_r2_artifacts.py` for a dry run. Review the candidates before running `python scripts/prune_r2_artifacts.py --apply`. The script never deletes raw source objects or allow-listed latest artifacts.


## Phase 7 implementation update

A second reviewable register is now available at [feature_availability_audit.csv](feature_availability_audit.csv). It includes source-family classification, field-specific evidence requirements, proxy-risk flags and explicit review fields for all 125 active features. All remain `NOT_VERIFIED`. A test compares the register against the frozen Phase 6 feature list and fails if a feature is omitted, duplicated, or silently marked verified.

The Streamlit analyst workbench exposes calibration, fold stability, subgroup fairness, TreeSHAP, numeric drift and OOD diagnostics. These are analysis tools, not completed evidence: calibration and fairness require matured labelled observations; drift and OOD require a representative reference population. The app does not persist applicant-level scoring history.


The Streamlit application now checks this audit register at startup. While any active feature remains `NOT_VERIFIED`, single and batch scoring controls remain disabled until the analyst explicitly acknowledges research-only use. This acknowledgement does not verify feature timing or authorise lending use.
