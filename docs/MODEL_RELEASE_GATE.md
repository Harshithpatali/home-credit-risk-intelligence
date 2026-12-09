# Model release gate — Phase 4 baseline vs Phase 6 dashboard scorer

## Current decision

**No scorer is approved for production lending decisions.** Phase 4 is frozen as a research baseline. Phase 6 remains the active portfolio dashboard scorer, with research-only safeguards because its 125-feature point-in-time availability is not proven.

| Control | Phase 4 historical scorer | Phase 6 application-only scorer |
|---|---|---|
| Feature contract | Historical full-feature pipeline | 125 application-only features |
| Validation evidence | Repeated nested development validation | Phase 6 candidate benchmark |
| Frozen artefact | Yes; latest R2 scorer, model and manifest | Separate Phase 6 bundle |
| Point-in-time feature evidence | Not independently verified | 125/125 NOT_VERIFIED |
| Compatible external cohort | Not available | Not available |
| Eligible for production lending | No | No |

## Non-negotiable promotion gates

1. **Feature parity:** exact ordered feature names, transformations, missing-value policy, category handling and schema fingerprint must match between training, validation and scoring.
2. **Point-in-time evidence:** every active input must have source-level proof it existed before the decision timestamp. Application-table membership alone is insufficient.
3. **Independent maturity:** the external cohort must have a compatible target, complete outcome window, censoring rules, provenance, licence and applicant-independence evidence.
4. **Frozen evaluation:** scorer, calibrator, threshold and checksums are locked before external outcomes are accessed. No external refit, recalibration or threshold selection.
5. **Operational policy:** threshold and expected-cost trade-offs require an independently reviewed cost model and documented policy approval; F1 maximization is not a lending policy.
6. **Fairness and reliability:** subgroup estimates require adequate denominators and uncertainty intervals. Small groups are flagged for review, not ranked as definitive fairness outcomes.
7. **Release approval:** a separate reviewer signs the evidence and release decision. A successful CI run is necessary but not sufficient.

## Phase 4 to Phase 6 integration rule

Do not load the Phase 4 historical scorer into the Phase 6 application-only dashboard. The feature contracts are different. Do not report Phase 4 metrics as evidence for Phase 6. Any future integration requires a new, explicit feature mapping and parity audit, and must remain blocked until the Phase 6 feature register is fully evidenced.

## Current release blockers

- The Phase 6 feature register contains 125 rows, all `NOT_VERIFIED`.
- No compatible independently matured external cohort has been accepted.
- Phase 4's external evaluator is scoped to the historical Phase 4 scorer and does not validate Phase 6.
- The Phase 4 diagnostic threshold is not cost-optimal or policy-approved.
- Subgroup review is descriptive and is not a fair-lending certification.

The governance scripts and tests enforce register structure and fail-closed status handling. They do not manufacture source evidence or certify legal compliance.
