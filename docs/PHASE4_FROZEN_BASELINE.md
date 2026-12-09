# Phase 4 frozen baseline — governance record

**Status: FROZEN — development baseline only**  
**Run:** `20261209T062343Z`  
**GitHub Actions:** [Phase 4 successful run](https://github.com/Harshithpatali/home-credit-risk-intelligence/actions/runs/48243276684)

## Frozen artefacts

The successful Phase 4 run published and the R2 bucket was independently checked for these objects:

| R2 object | Verified |
|---|---|
| `phase4/frozen/latest/frozen_lightgbm_scorer.joblib` | Present |
| `phase4/frozen/latest/development_refit_lightgbm.joblib` | Present |
| `phase4/frozen/latest/frozen_model_manifest.json` | Present |
| `phase4/reliability/latest/phase4_reliability_report.json` | Present |

The frozen scorer contains nine LightGBM ensemble members. The frozen diagnostic threshold is **0.17152443838082307**. The scorer, calibration and threshold are not approved lending policy.

## Nested development validation

Three repeated nested evaluations reported:

| Metric | Repeat 1 | Repeat 2 | Repeat 3 |
|---|---:|---:|---:|
| ROC-AUC | 0.78312 | 0.78351 | 0.78223 |
| PR-AUC | 0.27820 | 0.27792 | 0.27664 |
| Brier | 0.06608 | 0.06609 | 0.06617 |
| Log loss | 0.23821 | 0.23817 | 0.23856 |
| F1 at nested threshold | 0.33327 | 0.33353 | 0.33265 |
| Recall at nested threshold | 0.44486 | 0.43228 | 0.42447 |
| Precision at nested threshold | 0.26644 | 0.27151 | 0.27349 |

Top-decile lift was 3.6943, 3.6938 and 3.6762. These are repeated nested development estimates. They are not temporal validation, independent external validation, or evidence of lending suitability.

## Subgroup review

The Phase 4 report reviewed 76 prior subgroup rows. Small groups were flagged for caution. Examples include unemployed (n=21), maternity leave (n=5), and students (n=11). Their apparent gaps and error rates are unstable because of the small denominators. Larger groups such as Industry type 12 (n=310) and Transport type 3 (n=965) also warrant review. This is descriptive screening, not a fair-lending determination or certification.

## Freeze controls

- Routine Phase 3 completion no longer triggers Phase 4 automatically.
- Phase 4 workflow dispatch requires an explicit `allow_refreeze` decision.
- The script refuses to overwrite any existing `phase4/frozen/latest/**` object unless `PHASE4_ALLOW_REFREEZE=true`.
- A refreeze must be accompanied by a written rationale, updated validation record and review of downstream consumers.
- Do not delete the four listed latest artefacts during R2 cleanup.

## Remaining blockers

1. The external validation report says `blocked_no_compatible_new_labelled_cohort_yet`. No direct external validation is claimed.
2. The active Phase 6 application-only scorer has 125 features. Phase 4's historical full-feature scorer uses a different feature contract. Phase 4 metrics must not be attributed to Phase 6.
3. All 125 Phase 6 feature rows remain `NOT_VERIFIED` for point-in-time availability.
4. The diagnostic threshold maximizes F1 on development OOF scores. It is not a cost-optimal, operationally approved or legally reviewed lending threshold.
5. Phase 4 subgroup differences do not establish disparate impact or legal compliance.

**Release decision:** keep Phase 4 frozen as a reproducible research baseline. Do not promote it to Phase 6 or use it for real credit decisions.
