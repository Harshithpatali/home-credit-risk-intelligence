# Phase 8 — independent cohort intake checklist

Use this checklist before placing any candidate cohort in the private R2 bucket. Do not upload restricted data until the licence and access basis are reviewed.

## Required cohort manifest

Create a JSON manifest with the fields below. Values are intentionally blank: the template is not a valid evaluation attestation.

- `source_name`
- `source_documentation_uri`
- `license_or_access_basis`
- `cohort_start_date`, `cohort_end_date`
- `target_name` (must be `TARGET` for the current Phase 4 evaluator)
- `target_definition`
- `target_observation_window`
- `target_maturity_confirmed` (must be independently evidenced)
- `features_available_at_application`
- `feature_pipeline_version`
- `independent_of_home_credit_train`
- `reviewed_for_target_compatibility`
- `evidence_bundle_r2_key`
- `reviewer`, `reviewed_at_utc`
- `feature_schema_sha256`
- `point_in_time_audit_status` (must be `passed`)

The evaluator also requires an evidence bundle with four distinct categories:
`source_and_license`, `target_definition_and_maturity`, `applicant_independence`, and `feature_lineage_and_point_in_time`. Each item must identify an HTTPS or private R2 object URI and a SHA-256 digest. The evaluator downloads and checks each artifact.

## Candidate disposition

| Candidate | Permitted current use | Not permitted claim |
|---|---|---|
| Home Credit 2024 Stability | Separate transferability/stability research after licensing and schema review | Direct validation of the 2018 target or Phase 6 scorer |
| Give Me Some Credit | Separate benchmark after licensing and target mapping review | Direct external validation without target/horizon equivalence |
| New independently sourced lender cohort | Potential direct validation only after all manifest and evidence gates pass | No claim based on a dataset name or unverified manifest flags |

## Execution sequence

1. Record provenance, licence and permitted use before acquisition.
2. Establish index/decision date, event definition, observation horizon and maturity/censoring rules.
3. Verify applicant independence and duplicate/overlap checks.
4. Establish point-in-time feature lineage and exact schema/order.
5. Freeze scorer, calibration, threshold and checksums before outcomes are accessed.
6. Have an independent reviewer sign the manifest and evidence bundle.
7. Run `scripts/evaluate_frozen_external_cohort.py` only after every gate passes.
8. Preserve the report, checksums, manifest and evidence bundle. No recalibration or threshold adjustment is allowed in the external evaluation.

## Scorer scope

The current Phase 4 evaluator uses the Phase 4 historical full-feature scorer. It does not evaluate the Phase 6 application-only 125-feature dashboard bundle. A separate Phase 6 evaluator must be implemented against a separately frozen Phase 6 bundle and its own feature manifest; it must remain blocked until the 125-feature point-in-time audit passes.

## Current disposition

**No compatible independently matured cohort is approved. External validation remains NOT EVALUATED.** A failed gate is not a reason to weaken the manifest requirements.
