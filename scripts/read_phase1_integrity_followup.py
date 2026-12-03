"""Read the latest completed Phase 1 follow-up reports from private Cloudflare R2."""
import csv, io, json, os
import boto3

s3=boto3.client("s3",endpoint_url=os.environ["R2_ENDPOINT_URL"],region_name="auto")
bucket=os.getenv("R2_BUCKET","home-credit-risk-data")
prefix="phase1-audit/followup/latest/"
def read_json(name):
    return json.loads(s3.get_object(Bucket=bucket,Key=prefix+name)["Body"].read())
def read_csv(name):
    return list(csv.DictReader(io.StringIO(s3.get_object(Bucket=bucket,Key=prefix+name)["Body"].read().decode("utf-8"))))
report=read_json("phase1_followup_report.json")
fk=read_csv("phase1_fk_reconciliation.csv")
comp=read_csv("phase1_composite_key_audit.csv")
miss=read_csv("phase1_missingness_dictionary.csv")
dictionary=read_csv("phase1_dictionary.csv")
print("REPORT_RUN_ID",report.get("run_id"))
print("\nFOREIGN_KEY_RECONCILIATION")
for r in fk: print(json.dumps(r,sort_keys=True))
print("\nORPHAN_KEY_EXAMPLES_TOP_20_PER_RELATION")
for item in report.get("orphan_key_exports",[]):
    rows=read_csv(item["file"])
    print("ORPHAN_EXPORT",item["file"],"rows",len(rows))
    for row in rows[:20]: print(json.dumps(row,sort_keys=True))
print("\nINSTALLMENTS_DUPLICATE_KEY_SUMMARY")
print(json.dumps(report.get("installments_duplicate_key_summary",{}),sort_keys=True))
print("\\nORPHAN_KEY_PROFILES")
for row in report.get("orphan_key_profiles",[]): print(json.dumps(row,sort_keys=True))
print("\\nPREVIOUS_APPLICATION_CHILD_ORPHAN_OVERLAP")
for row in report.get("previous_application_child_orphan_overlap",[]): print(json.dumps(row,sort_keys=True))
print("\\nINSTALLMENTS_DUPLICATE_VARIATION_SUMMARY")
print(json.dumps(report.get("installments_duplicate_variation_summary",{}),sort_keys=True))
for row in report.get("installments_duplicate_variation_examples",[]): print(json.dumps(row,sort_keys=True))
for row in report.get("installments_duplicate_key_examples",[]): print(json.dumps(row,sort_keys=True))
print("\nCOMPOSITE_KEY_AUDIT")
for r in comp: print(json.dumps(r,sort_keys=True))
near=[r for r in miss if r.get("near_empty_95pct","").lower()=="true"]
struct=[r for r in miss if r.get("structural_missingness_candidate","").lower()=="true"]
unmatched=[r for r in miss if r.get("dictionary_matched","").lower()!="true"]
print("\nNEAR_EMPTY_COLUMNS")
for r in near: print(json.dumps(r,sort_keys=True))
print("\nSTRUCTURAL_MISSINGNESS_CANDIDATES")
for r in struct: print(json.dumps(r,sort_keys=True))
print("\nUNMATCHED_DATASET_COLUMNS_COUNT",len(unmatched))
for r in unmatched: print(json.dumps({"table":r["table"],"column":r["column"],"missing_pct":r["missing_pct"],"dtype":r["dtype"]},sort_keys=True))
print("\nUNMATCHED_COLUMNS_BY_TABLE")
from collections import Counter
for table,n in sorted(Counter(r["table"] for r in unmatched).items()):
    print(json.dumps({"table":table,"unmatched_count":n},sort_keys=True))
print("\nDICTIONARY_TABLE_LABELS")
labels=sorted({r.get("table","") for r in dictionary})
for x in labels: print(repr(x))
print("\nDICTIONARY_MATCH_SUMMARY",json.dumps({
 "dictionary_rows":len(dictionary),"dataset_columns":len(miss),
 "matched_dataset_columns":sum(r.get("dictionary_matched","").lower()=="true" for r in miss),
 "unmatched_dataset_columns":len(unmatched),"near_empty_columns":len(near),
 "structural_candidates":len(struct)},sort_keys=True))
