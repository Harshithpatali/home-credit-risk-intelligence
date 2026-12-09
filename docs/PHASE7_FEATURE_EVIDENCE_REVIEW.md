# Phase 7 — 125-feature source-evidence desk review

**Review date:** 2026-12-09  
**Review type:** AI-assisted repository and public-document desk review  
**Human source-owner / independent reviewer sign-off:** Pending  
**Release decision:** BLOCKED — all 125 features remain `NOT_VERIFIED`

## Executive result

The active Phase 6 schema contains 125 application-only inputs. Each row in [`feature_availability_audit.csv`](feature_availability_audit.csv) now has an individual disposition reason, source-document reference, code-lineage reference where applicable, and the exact evidence still required.

| Feature family | Count | Desk-review disposition |
|---|---:|---|
| Raw application fields | 64 | `NOT_VERIFIED` |
| External credit scores | 3 | `NOT_VERIFIED` |
| Property / assessment fields | 47 | `NOT_VERIFIED` |
| Credit-bureau enquiry counts | 6 | `NOT_VERIFIED` |
| Sentinel-derived indicator | 1 | `NOT_VERIFIED` |
| Application ratios | 4 | `NOT_VERIFIED` |
| **Total** | **125** | **0 verified; 125 not verified** |

No row was promoted to `VERIFIED_PRE_DECISION` or `EXCLUDED`. The review did not have access to original per-applicant capture/ingestion events, a reliable application decision timestamp, external provider logs, or property valuation history. Assigning a positive or negative point-in-time disposition without those records would overstate the evidence.

## Sources reviewed

1. **Canonical dataset source:** [Home Credit Default Risk — official Kaggle competition data page](https://www.kaggle.com/competitions/home-credit-default-risk/data). Its dataset description identifies `application_{train|test}.csv` as a static one-row-per-loan table and lists the separate bureau, previous-application, monthly-balance and installment tables. It also lists `HomeCredit_columns_description.csv` as the column dictionary.
2. **Readable secondary copy of the dictionary:** [HomeCredit_columns_description.csv on Hugging Face](https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/blob/main/HomeCredit_columns_description.csv). This is used for field semantics only; it is not treated as the authoritative event log or proof of timestamp availability. The original competition file remains the canonical reference.
3. **Feature selection and training lineage:** [`scripts/phase6_clean_application_benchmark.py`](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/scripts/phase6_clean_application_benchmark.py).
4. **Inference transformations and schema handling:** [`dashboard/inference.py`](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/dashboard/inference.py).
5. **Source cleaning and historical-table relationship logic:** [`scripts/feature_engineering.py`](https://github.com/Harshithpatali/home-credit-risk-intelligence/blob/main/scripts/feature_engineering.py) and [`docs/PHASE1_DATA_CLEANING_POLICY.md`](PHASE1_DATA_CLEANING_POLICY.md). These support code-lineage review but do not prove per-feature decision-time availability.

**Important distinction:** the public data description and column dictionary establish what the competition files represent and describe field semantics. They do not establish that an individual value was captured, ingested, frozen and available before the real credit decision for that applicant.

## Family-level findings

### Raw application fields — 64

The competition documentation describes the application file as static. The data dictionary supplies field meanings, including application-related relative-day variables, but the extract does not provide a per-row source capture timestamp, ingestion timestamp, version history, or a verified credit-decision timestamp. Even a field that appears inherently application-related cannot be approved from table membership alone.

**Required next evidence:** original application-form/data-capture specification, event-level capture and ingestion timestamps, source update history, and the actual decision timestamp joined to each application. For date-relative fields, document the precise reference event and sign convention.

### External credit scores — 3 (`EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`)

The public dictionary identifies external-source score fields but the available extract does not establish the provider identity, request/response times, score-generation time, refresh cadence, or which score version was used.

**Required next evidence:** provider contracts/data dictionaries, per-applicant request and response logs, score-generation timestamps, refresh/version policy, and the decision timestamp.

### Property / assessment fields — 47

The dictionary describes property characteristics and summary variants such as AVG, MODE and MEDI. These suffixes describe data representation; they do not establish the underlying property's observation date, valuation provider, refresh process, or when the value entered the application record.

**Required next evidence:** original valuation/assessment source, provider and observation date, ingestion/update timestamps, application linkage, and proof the value was not backfilled or refreshed after the decision.

### Credit-bureau enquiry counts — 6

The field names and dictionary describe enquiry counts over hour/day/week/month/quarter/year intervals. Those labels do not replace the underlying event log or prove the count snapshot was finalized before the actual decision.

**Required next evidence:** bureau enquiry event records and timestamps, request/response or snapshot cutoff, aggregation specification, and the application decision timestamp.

### Sentinel-derived indicator — 1 (`DAYS_EMPLOYED_ANOMALY`)

The inference code deterministically derives the indicator from `DAYS_EMPLOYED=365243` and masks the sentinel in the model input. The transformation is reproducible and visible in code. It inherits the unresolved timing and authoritative sentinel-semantics evidence gaps of the source field.

**Required next evidence:** authoritative source documentation for the sentinel plus capture/ingestion and decision timestamps for the source value.

### Application ratios — 4

The inference code defines the ratios from `AMT_CREDIT`, `AMT_INCOME_TOTAL`, `AMT_ANNUITY` and `AMT_GOODS_PRICE`. The formulas are traceable, but derived features inherit the availability status of every input field. A reproducible formula is not proof that its inputs existed before the decision.

**Required next evidence:** point-in-time evidence for both source fields per ratio, source field definitions, and parity confirmation between training and inference formulas.

## Governance and status semantics

- `DESK_REVIEWED_NOT_VERIFIED` means the available public documentation and repository implementation were inspected and a reason for the unresolved disposition was recorded. It is **not** an approval.
- `NOT_VERIFIED` remains the machine-enforced availability status for every row.
- The legacy `reviewer` and `review_date` approval fields remain blank because no human reviewer has signed off on source evidence.
- The new `reviewed_on` field records the desk-review date; it must not be interpreted as a human approval date.
- `evidence_reference` remains blank until a feature has actual applicant-level evidence sufficient to support a verified or excluded disposition. General documentation is recorded separately in `source_document_reference`.
- Sensitive-adjacent fields retain proxy-risk review flags. This is a screening marker, not a legal conclusion or fairness approval.

## Next evidence collection sequence

1. Obtain the original competition dictionary from the licensed Kaggle source and preserve its checksum and acquisition metadata.
2. Obtain original Home Credit application event/capture records and decision timestamps, or document that they are unavailable.
3. Obtain provider logs for external scores and bureau enquiries.
4. Obtain property assessment source lineage and refresh history.
5. Build a per-applicant as-of evidence join; test that each source value's capture and ingestion timestamps precede the decision timestamp.
6. Have a human reviewer independently inspect each evidence bundle and record reviewer identity, review date, source locator, and disposition.
7. Re-run the fail-closed validator. Only then may a status change be considered.

## Release boundary

Phase 6 remains **research-only**. No Phase 4 metric, public dictionary entry, source-table presence, synthetic fixture, or code-level formula can substitute for the missing per-applicant point-in-time evidence. Do not promote or expose the Phase 6 scorer for lending decisions until the full evidence register and all other release gates are independently reviewed.
