# Phase 8 — Independent external validation gate

## Current decision: NOT EVALUATED

The repository does not currently contain a cohort that has been demonstrated to be compatible with the Home Credit Default Risk target and the frozen Phase 6 feature schema. Do not publish external ROC-AUC, PR-AUC, calibration, or threshold metrics until the checks below are independently evidenced.

A dataset being labelled "credit default" is not enough. Different populations, products, default definitions, observation windows, selection mechanisms and maturity rules can change the meaning of the target.

## Mandatory compatibility evidence

| Gate | Required evidence | Fail-closed condition |
|---|---|---|
| Licensing and provenance | Dataset licence, permitted use, source owner, acquisition record | Unknown/restricted licence |
| Target semantics | Operational definition of payment difficulty/default; event and censoring rules | Target meaning differs or is ambiguous |
| Observation window | Index/decision date, outcome horizon, start/end rules | Horizon cannot be reconciled |
| Outcome maturity | Proof every included record had a complete opportunity to mature | Immature or censored outcomes mixed into negatives |
| Applicant independence | Unique applicant identifiers and overlap check against source cohort | Duplicates or source-cohort overlap |
| Feature mapping | Exact mapping, units, missingness, category semantics and schema fingerprint | Unsupported or lossy mapping |
| Point-in-time lineage | Source event and ingestion timestamps proving each feature preceded decision | Post-decision or unknown feature timing |
| Population shift | Population/product/channel/country comparison and limitations | Differences not described |
| Frozen evaluation | Frozen scorer, calibrator and threshold hashes; no refit or threshold tuning | Any evaluation-time fitting |

## Reporting protocol

1. Freeze the model, calibration object, feature schema, and any analysis threshold before accessing cohort outcomes.
2. Verify the evidence bundle and SHA-256 hashes.
3. Apply the exact frozen feature mapping and scoring path.
4. Report cohort size, event prevalence, missingness, schema coverage, ROC-AUC, PR-AUC, Brier, log loss, calibration intercept/slope, reliability table and subgroup metrics with uncertainty.
5. Report population differences and limitations. Do not silently recalibrate, refit, or change thresholds on the external cohort.
6. If the target or observation window is not equivalent, label the study **transferability / transportability analysis**, not direct external validation.

The existing `scripts/evaluate_frozen_external_cohort.py` implements a frozen-evaluation path with manifest, evidence-bundle, schema and ID-overlap checks. It must be run only after an independently reviewed cohort manifest and evidence bundle satisfy the requirements above. A successful script run proves execution and evidence checks, not universal generalisability.

## Candidate assessment

- Home Credit 2024 Stability is a distinct competition and can support a separate stability/transferability study; it is not automatically the same outcome cohort.
- Give Me Some Credit has a different target definition and feature schema; it is not direct validation.
- No direct external validation result is claimed by this repository at this time.

## Release status

`external_validation_status = NOT_EVALUATED_COMPATIBLE_COHORT_UNAVAILABLE`

Keep this status until all gates pass and the frozen evaluation report has been independently reviewed.


## Important scorer-scope distinction

The existing `scripts/evaluate_frozen_external_cohort.py` currently loads the Phase 4 frozen ensemble and requires its frozen feature schema (the historical full-feature pipeline). It does **not** evaluate the active Phase 6 application-only 125-feature Streamlit bundle. Phase 4's historical-feature lineage is also not independently point-in-time verified.

Therefore, even if the current Phase 4 evaluator passes its own manifest and cohort checks, its result must not be presented as independent validation of the active Phase 6 scorer. A separate Phase 6 evaluator and manifest protocol must be implemented and reviewed before external results can be attributed to the active dashboard model.


## Intake and execution controls

See [PHASE8_COHORT_INTAKE.md](PHASE8_COHORT_INTAKE.md) for the evidence bundle, manifest intake checklist, candidate disposition and execution sequence. The evaluator requires four evidence categories and verifies each artifact's SHA-256 before scoring.

The Phase 4 baseline is documented in [PHASE4_FROZEN_BASELINE.md](PHASE4_FROZEN_BASELINE.md). Its current latest R2 artefacts are frozen against routine overwrite. The Phase 4 workflow is manual-only and a refreeze requires an explicit `allow_refreeze=true` input. The script independently checks the R2 prefix and fails closed unless `PHASE4_ALLOW_REFREEZE=true`.

**Scope warning:** the existing evaluator loads the Phase 4 historical full-feature scorer. It does not validate the Phase 6 application-only 125-feature dashboard scorer. No Phase 6 external evaluation may be claimed from Phase 4 results.

**Current external validation status:** `NOT_EVALUATED_COMPATIBLE_COHORT_UNAVAILABLE`. No compatible independently matured cohort has been approved.
