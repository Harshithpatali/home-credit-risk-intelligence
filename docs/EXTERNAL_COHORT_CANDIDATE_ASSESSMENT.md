# External cohort candidate assessment

**Decision:** no publicly available labelled cohort has been accepted as a direct external validation set for the frozen 456-feature Home Credit Default Risk scorer.

## Target-definition constraint

The 2018 Home Credit column dictionary describes `TARGET=1` as payment difficulties: a late payment of more than X days on at least one of the first Y instalments. The public dictionary does not reveal the values of X or Y. This means a later cohort cannot be declared label-compatible merely because its target is called “default” or “payment difficulty”; the data owner must confirm the operational definition and observation window.

Source reference: https://www.kaggle.com/competitions/home-credit-default-risk

## Candidate A — Home Credit Credit Risk Model Stability (2024)

Official competition page: https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data

This is the strongest candidate for a separate transferability/stability study because it is a later competition hosted by Home Credit Group. It contains a new set of application cases, uses `case_id`, `date_decision` and `WEEK_NUM`, and has a large collection of relational tables. The competition describes its target as whether a client defaults on a specific credit case after a period. The data page lists 138 files, approximately 26.77 GB and 2,588 columns.

**Why it is not a direct external test for this scorer:**
- Its target is a later default outcome for a credit case; the 2018 dataset target is a different payment-difficulties label at application level. Target compatibility is not established.
- The identifiers and relational schema differ (`case_id` rather than `SK_ID_CURR`), and the feature set is different.
- The exact 456 Home Credit 2018 engineered features are not present as an identical input schema.
- The competition rules govern access and use. Download only after accepting and reviewing those rules.

**Recommended use:** a separate 2024 temporal/stability benchmark with its own point-in-time feature pipeline, weekly/chronological splits, and LightGBM model trained under that cohort's target. It can demonstrate transferability and temporal stability at Home Credit, but it must not be reported as external validation of the frozen 2018 scorer.

## Candidate B — Give Me Some Credit

Official competition page: https://www.kaggle.com/competitions/GiveMeSomeCredit/data

The competition asks for financial distress over the next two years. Its target, `SeriousDlqin2yrs`, is defined as serious delinquency (90+ days past due), and the dataset page lists 29 columns.

**Why it is not a direct external test:**
- The event definition and observation horizon differ from the Home Credit 2018 payment-difficulties target.
- The small 29-column application schema cannot supply the frozen 456 features.
- Using it with a separately trained/harmonized model would be a distinct benchmark, not a frozen-model external evaluation.

## Direct external evaluation gate

The manual workflow `.github/workflows/phase4-external-evaluation.yml` accepts only a cohort with:
- independent applicants not in the original Home Credit train data;
- the same documented target meaning and a matured observation window;
- the exact frozen feature names, order and definitions from the current pipeline;
- features available at the original application decision time;
- an evidenced data licence/access basis and cohort lineage.

The workflow verifies target column, binary/mature labels, exact feature schema, applicant ID disjointness, and frozen scorer checksum. It does not train, recalibrate or adjust the threshold.

No compatible new cohort is currently available in the project R2 bucket. The direct external evaluation must remain blocked until a licensed lender/Home Credit cohort with matching target semantics and feature lineage is provided. Do not relabel either competition's test set or substitute a different default/delinquency target.


## 2026-12 evaluator hardening

The feature-engineering report now explicitly records `point_in_time_status=not_proven` and `external_evaluation_eligible=false`. This is intentional: the existing aggregate builder has no independently verified per-record application-time cutoff. It must not be silently described as leakage-safe.

The external evaluator now additionally requires:
- A versioned evidence bundle in R2, with checksummed artifacts in four categories: source/licence, target definition and maturity, applicant independence, and feature lineage/point-in-time availability.
- A named reviewer and explicit UTC review timestamp.
- A SHA-256 fingerprint of the ordered frozen feature-name list.
- An explicit passing point-in-time audit status.
- Disjointness from both the original labelled training and unlabelled competition test applicant IDs.

The evidence bundle checksums establish artifact integrity, not the truth of the claims inside those artifacts. Human review by a qualified data owner/reviewer remains necessary. The manual approval input is not treated as a substitute for evidence. No cohort has been approved, and the evaluator must remain unused until a genuine compatible cohort and passing point-in-time audit exist.
