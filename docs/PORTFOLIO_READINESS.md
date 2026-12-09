# Portfolio readiness and release boundaries

**Project:** Home Credit Risk Intelligence  
**Release review:** 2026-12-09  
**Intended use:** personal data-science portfolio and educational demonstration

## Release summary

The project is suitable to showcase for data science, risk analytics, credit-risk analysis, model validation and entry-level machine-learning roles. It demonstrates a complete research workflow: public-data ingestion and integrity checks, relational and statistical audits, feature engineering, model comparison, calibration analysis, inference-bundle checks, batch scoring, dashboard delivery and explicit model governance.

This is a portfolio-readiness statement, **not** a production-readiness or lending-approval statement.

## Model tracks must remain separate

| Track | Frozen / active scope | What its evidence supports | What it does not support |
|---|---|---|---|
| Phase 4 | Frozen historical full-feature LightGBM baseline with nine ensemble members | Reproducibility and repeated nested development-validation evidence for that historical feature contract | Phase 6 validation, temporal validity, independent external validity, fair-lending certification or lending approval |
| Phase 6 | Active application-only dashboard bundle with 125 features | Application-only development benchmark and software/inference demonstration | Verified point-in-time availability, external validation or production lending use |

The Phase 4 diagnostic threshold and metrics must not be copied into Phase 6 reporting. The two feature contracts and validation scopes differ. The Phase 4 baseline remains frozen; changes require the documented explicit refreeze process and new evidence.

## Feature provenance status

The 125-row Phase 6 feature register has an AI-assisted repository and public-document desk review. Each row has a recorded reason, source-document reference, code-lineage reference where applicable, and remaining evidence requirement. This is not a human source-owner review.

- Current status: **125/125 NOT_VERIFIED** for original decision-time availability.
- Human reviewer identity and approval date remain blank until a qualified reviewer inspects source evidence.
- The public competition extract and dictionary do not provide the original applicant-level capture, ingestion, refresh and decision event records needed to prove point-in-time availability.
- Derived features inherit the unresolved availability of their source inputs.
- No feature status should be promoted without a traceable evidence bundle and human review.

See [the feature evidence review](PHASE7_FEATURE_EVIDENCE_REVIEW.md), [the CSV register](feature_availability_audit.csv), and [the feature governance policy](PHASE7_FEATURE_AVAILABILITY_AUDIT.md).

## Validation boundaries

1. Phase 4 metrics are repeated nested development estimates for the Phase 4 historical scorer.
2. Phase 6 candidate metrics are development comparisons for a separate application-only model.
3. The Kaggle competition test split is unlabelled; predictions on it are not measured performance.
4. No compatible, independently matured external cohort has been accepted.
5. The previous random holdout is not a fresh final test.
6. Calibration diagnostics require appropriate labelled outcomes; subgroup diagnostics require adequate sample sizes and uncertainty intervals.
7. Drift and out-of-distribution tools require a representative, versioned reference population.
8. SHAP values describe model attribution, not causal effects, confidence intervals or approved adverse-action reasons.

## Dashboard capabilities

The Streamlit application exposes:

- Project and governance overview with separate Phase 4 and Phase 6 summaries.
- SQL exploratory analysis and source data-quality evidence.
- Model benchmark metrics and calibration evidence where published.
- Single-applicant and batch probability scoring, with downloadable outputs.
- Full feature-vector inspection for a scored applicant.
- Optional local TreeSHAP explanation where supported by the loaded model.
- Calibration, subgroup, drift and out-of-distribution diagnostics for suitable uploaded reference/evaluation data.

The application requires a research-only acknowledgement while feature timing remains unverified. It does not expose a lending approval/rejection decision or define a lending threshold.

## Responsible use

- Do not use the model to approve, decline, price, rank or otherwise make decisions about real credit applicants.
- Do not describe the project as production-approved, temporally validated, independently externally validated or fair-lending certified.
- Do not claim that the 125 feature rows have human-verified point-in-time availability.
- Do not present Phase 4 metrics as Phase 6 performance.
- Do not interpret predicted probability as model confidence or a guaranteed outcome.
- Do not treat display bands, diagnostic thresholds or feature attributions as lending policy.

## Portfolio release checklist

- [x] Phase 4 baseline retained as frozen; no model refit or threshold change in this portfolio-readiness update.
- [x] Phase 4 and Phase 6 scopes documented separately.
- [x] 125-feature evidence register published with explicit desk-review reasons and unresolved evidence gaps.
- [x] Public-data and point-in-time limitations documented.
- [x] Dashboard project/governance overview added alongside existing scoring and reliability features.
- [ ] Original operational event records and independent human source-owner review — unavailable for this public-data portfolio; not a condition for showcasing the project, but remains a blocker to point-in-time approval.
- [ ] Compatible independently matured external validation cohort — not available; external validation remains not evaluated.

## Suggested recruiter description

**Home Credit Risk Intelligence — End-to-End Credit Risk Analytics Platform**  
Built a public-data credit-risk research platform covering data integrity audits, application-only feature engineering, LightGBM modelling, repeated development validation, probability calibration, batch inference, Streamlit analytics and a 125-feature provenance register. Implemented explicit release gates and documented why public competition data cannot establish original decision-time feature availability or independent external validity.

**Technology:** Python, SQL, DuckDB, Polars, Pandas, LightGBM, scikit-learn, Streamlit, GitHub Actions, Cloudflare R2.

---

*This document records the portfolio scope and evidence boundaries as of 9 December 2026. A successful portfolio release does not change any model-governance status or authorize real-world credit decisions.*
