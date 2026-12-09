# Feature availability audit — Phase 7

**Current status: BLOCKED pending source evidence.** The Phase 6 model has 125 engineered features. Every feature is listed below and deliberately starts as `NOT_VERIFIED`. No feature is approved merely because it appears in the application table.

## Evidence required

For every feature, establish the source system, original event/capture timestamp, ingestion timestamp, decision timestamp, refresh/update policy, and whether the value could have been populated or revised after the credit decision. Cite the actual data dictionary, provider contract/API documentation, event logs, or source-system lineage in `evidence_reference`. A generic source-table name is not sufficient evidence.

- **Application fields:** original application form/data dictionary and field capture/ingestion timestamps.
- **External credit scores:** provider identity, request/response timestamps, refresh cadence, consent and lineage.
- **Credit-bureau enquiry fields:** bureau query event timestamp and proof the query preceded the decision.
- **Property/assessment fields:** valuation provider and valuation/ingestion timestamps.
- **Derived fields:** verify the source fields and deterministic transformation; preserve the source lineage.
- **Proxy-risk fields:** review legal/ethical relevance, group disparities and whether a seemingly neutral field proxies protected or sensitive attributes.

## Status vocabulary

- `NOT_VERIFIED`: no adequate evidence has been reviewed.
- `VERIFIED_PRE_DECISION`: evidence establishes availability before the defined decision timestamp.
- `EXCLUDED`: evidence shows the feature was unavailable, post-decision, or cannot be safely established.

Only a documented, independently reviewed evidence record may change a status. Do not infer a safe status from feature names.

## Model release gate

The production-style scoring gate must remain closed until all active model features have an approved pre-decision status. This dataset does not currently provide an independently audited decision timestamp, so this repository cannot complete that proof by code alone.

## Related artefacts
- `docs/PHASE7_FEATURE_EVIDENCE_REVIEW.md` — dated desk review of all 125 rows, feature-family findings, explicit unresolved reasons, source-document references, code-lineage references, and remaining evidence required.

- `docs/FEATURE_AVAILABILITY_REGISTER.csv` — initial feature inventory.
- `docs/feature_availability_audit.csv` — reviewable 125-feature evidence register.
- `docs/PHASE7_FEATURE_GOVERNANCE.md` — governance and limitations.


## Automated fail-closed validation

Run:

```bash
python scripts/validate_feature_availability_audit.py
pytest -q tests/test_feature_governance_validator.py tests/test_feature_availability_audit.py
```

The validator checks status vocabulary, duplicate/blank feature names and traceable reviewer evidence for every reviewed row. It returns `release_ready=false` while even one active feature is not `VERIFIED_PRE_DECISION`. A row cannot be marked verified or excluded without an evidence reference, reviewer and ISO-format review date. This validation checks register completeness; it cannot authenticate the truth of a source document or independently prove that an event preceded a historical decision.

**Current result:** 125 active features; 125 `NOT_VERIFIED`; zero verified. A 2026-12-09 AI-assisted desk review added per-feature reasons, public-document references, code-lineage references and evidence gaps. Human source-owner / independent reviewer sign-off remains pending. See `docs/PHASE7_FEATURE_EVIDENCE_REVIEW.md`. Phase 6 remains research-only and blocked from production-style promotion.
