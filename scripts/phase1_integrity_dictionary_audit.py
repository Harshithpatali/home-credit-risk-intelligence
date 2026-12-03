"""Phase 1 follow-up: relational integrity, composite keys, dictionary, missingness."""
from __future__ import annotations
import csv, hashlib, io, json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path
import boto3, duckdb, polars as pl

BUCKET=os.getenv("R2_BUCKET","home-credit-risk-data")
TABLES=["application_train.csv","application_test.csv","bureau.csv","bureau_balance.csv",
        "previous_application.csv","POS_CASH_balance.csv","credit_card_balance.csv","installments_payments.csv"]
COMPOSITE={
 "bureau_balance.csv":["SK_ID_BUREAU","MONTHS_BALANCE"],
 "POS_CASH_balance.csv":["SK_ID_PREV","MONTHS_BALANCE"],
 "credit_card_balance.csv":["SK_ID_PREV","MONTHS_BALANCE"],
 "installments_payments.csv":["SK_ID_PREV","NUM_INSTALMENT_VERSION","NUM_INSTALMENT_NUMBER"],
}
RELATIONS=[
 ("bureau.csv","SK_ID_CURR","applicant_population","SK_ID_CURR"),
 ("previous_application.csv","SK_ID_CURR","applicant_population","SK_ID_CURR"),
 ("bureau_balance.csv","SK_ID_BUREAU","bureau.csv","SK_ID_BUREAU"),
 ("POS_CASH_balance.csv","SK_ID_PREV","previous_application.csv","SK_ID_PREV"),
 ("credit_card_balance.csv","SK_ID_PREV","previous_application.csv","SK_ID_PREV"),
 ("installments_payments.csv","SK_ID_PREV","previous_application.csv","SK_ID_PREV"),
]
def q(x): return '"'+x.replace('"','""')+'"'
def lit(x): return "'"+x.replace("'","''")+"'"
def main():
    s3=boto3.client("s3",endpoint_url=os.environ["R2_ENDPOINT_URL"],region_name="auto")
    manifest=json.loads(s3.get_object(Bucket=BUCKET,Key="metadata/ingestion_manifest.json")["Body"].read())
    entries={x["key"].split("/",1)[-1]:x for x in manifest["files"]}
    run=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory(prefix="hc-phase1-followup-") as td:
        root=Path(td); con=duckdb.connect(":memory:")
        con.execute("SET threads=2"); con.execute("SET memory_limit='5GB'")
        views={}
        try:
            for f in TABLES+["HomeCredit_columns_description.csv"]:
                p=root/f; s3.download_file(BUCKET,entries[f]["key"],str(p))
                if p.stat().st_size!=int(entries[f]["size_bytes"]): raise RuntimeError("Manifest size mismatch: "+f)
                if f=="HomeCredit_columns_description.csv": continue
                v="v_"+f.replace(".","_"); views[f]=v
                con.execute(f"CREATE VIEW {q(v)} AS SELECT * FROM read_csv_auto({lit(str(p))},sample_size=50000,ignore_errors=false)")
            app="(SELECT SK_ID_CURR FROM v_application_train_csv UNION SELECT SK_ID_CURR FROM v_application_test_csv)"
            rel=[]
            for child,ck,parent,pk in RELATIONS:
                cv=views[child]; pv=app if parent=="applicant_population" else q(views[parent])
                row=con.execute(f"""WITH p AS (SELECT DISTINCT {q(pk)} AS k FROM {pv}),
                missing AS (SELECT DISTINCT c.{q(ck)} AS k FROM {q(cv)} c LEFT JOIN p ON c.{q(ck)}=p.k
                            WHERE c.{q(ck)} IS NOT NULL AND p.k IS NULL)
                SELECT (SELECT COUNT(*) FROM missing),
                       (SELECT COUNT(*) FROM {q(cv)} c LEFT JOIN p ON c.{q(ck)}=p.k
                        WHERE c.{q(ck)} IS NOT NULL AND p.k IS NULL),
                       (SELECT COUNT(*) FROM {q(cv)} WHERE {q(ck)} IS NULL)""").fetchone()
                rel.append({"child_table":child,"child_key":ck,"parent_table":parent,
                            "distinct_orphan_keys":int(row[0]),"orphan_rows":int(row[1]),"null_child_keys":int(row[2])})
            comp=[]
            for f,keys in COMPOSITE.items():
                v=q(views[f]); keyexpr=", ".join(q(k) for k in keys)
                nullcond=" OR ".join(f"{q(k)} IS NULL" for k in keys)
                total, distinct, nulls, duplicate_excess=con.execute(f"""SELECT COUNT(*), COUNT(DISTINCT ({keyexpr})),
                    COUNT(*) FILTER (WHERE {nullcond}),
                    COUNT(*)-COUNT(DISTINCT ({keyexpr}))-COUNT(*) FILTER (WHERE {nullcond})
                    FROM {v}""").fetchone()
                comp.append({"table":f,"key_columns":keys,"rows":int(total),"distinct_nonnull_keys":int(distinct),
                             "rows_with_null_key_component":int(nulls),"duplicate_key_excess_rows":int(duplicate_excess)})
            # Read dictionary as strings and normalize column names defensively.
            dp=root/"HomeCredit_columns_description.csv"
            raw=dp.read_bytes()
            text=raw.decode("cp1252",errors="replace")
            dict_rows=list(csv.DictReader(io.StringIO(text)))
            dict_cols=list(dict_rows[0].keys()) if dict_rows else []
            def pick(row,*names):
                for k in row:
                    if k and k.strip().lower() in [n.lower() for n in names]: return (row.get(k) or "").strip()
                return ""
            dictionary=[]
            for r in dict_rows:
                dictionary.append({"table":pick(r,"Table"),"row":pick(r,"Row","Column"),
                    "description":pick(r,"Description"),"special":pick(r,"Special"),
                    "additional_notes":pick(r,"Additional notes","Additional_Notes")})
            # Reconcile dictionary fields to measured missingness. Only explicit wording is a structural candidate.
            miss=[]
            for f,v in views.items():
                cols=con.execute(f"DESCRIBE SELECT * FROM {q(v)}").fetchall()
                n=int(con.execute(f"SELECT COUNT(*) FROM {q(v)}").fetchone()[0])
                for col,typ,*_ in cols:
                    nulls=int(con.execute(f"SELECT COUNT(*) FROM {q(v)} WHERE {q(col)} IS NULL").fetchone()[0])
                    pct=100*nulls/n if n else 0
                    def table_matches(label: str, source_file: str) -> bool:
                        label_norm=label.strip().lower()
                        source_norm=source_file.strip().lower()
                        if label_norm == "application_{train|test}.csv":
                            return source_norm in {"application_train.csv","application_test.csv"}
                        return label_norm.replace(".csv","")==source_norm.replace(".csv","")
                    d=next((x for x in dictionary if table_matches(x["table"],f) and x["row"].lower()==col.lower()),None)
                    desc=(d or {}).get("description",""); special=(d or {}).get("special","")
                    wording=(desc+" "+special).lower()
                    structural=any(t in wording for t in ["not applicable","if not applicable","only for","when applicable","no previous","no bureau","no credit"])
                    miss.append({"table":f,"column":col,"dtype":typ,"row_count":n,"null_count":nulls,
                      "missing_pct":round(pct,6),"near_empty_95pct":pct>=95,
                      "dictionary_matched":bool(d),"description":desc,"special":special,
                      "structural_missingness_candidate":structural,
                      "classification":"structural_candidate_dictionary_wording" if structural else
                        ("near_empty_review" if pct>=95 else "ordinary_or_unclassified")})
            # Detailed orphan-key exports: one row per unmatched child key with affected-row count.
            orphan_exports=[]
            for child,ck,parent,pk in RELATIONS:
                if parent=="applicant_population":
                    continue
                cv=views[child]; pv=q(views[parent])
                name="orphan_keys_"+child.replace(".csv","")+".csv"
                out_path=root/name
                sql=f"""COPY (
                    WITH p AS (SELECT DISTINCT {q(pk)} AS k FROM {pv})
                    SELECT c.{q(ck)} AS orphan_key, COUNT(*) AS affected_rows
                    FROM {q(cv)} c LEFT JOIN p ON c.{q(ck)}=p.k
                    WHERE c.{q(ck)} IS NOT NULL AND p.k IS NULL
                    GROUP BY c.{q(ck)}
                    ORDER BY affected_rows DESC, orphan_key
                ) TO {lit(str(out_path))} (HEADER, DELIMITER ',')"""
                con.execute(sql)
                orphan_exports.append({"file":name,"child_table":child,"child_key":ck,
                                       "distinct_orphan_keys":next(x["distinct_orphan_keys"] for x in rel if x["child_table"]==child),
                                       "orphan_rows":next(x["orphan_rows"] for x in rel if x["child_table"]==child)})
            # Profile orphan identifier ranges, concentration, and sibling-table overlap.
            orphan_profiles=[]
            orphan_sets={}
            for child,ck,parent,pk in RELATIONS:
                if parent=="applicant_population":
                    continue
                cv=views[child]; pv=q(views[parent])
                result=con.execute(f"""WITH p AS (SELECT DISTINCT {q(pk)} AS k FROM {pv}),
                    o AS (SELECT c.{q(ck)} AS k, COUNT(*) AS affected_rows
                          FROM {q(cv)} c LEFT JOIN p ON c.{q(ck)}=p.k
                          WHERE c.{q(ck)} IS NOT NULL AND p.k IS NULL
                          GROUP BY c.{q(ck)})
                    SELECT COUNT(*), COALESCE(SUM(affected_rows),0), MIN(k), MAX(k),
                           approx_quantile(k, 0.25), approx_quantile(k, 0.5), approx_quantile(k, 0.75),
                           MIN(affected_rows), approx_quantile(affected_rows,0.5), MAX(affected_rows)
                    FROM o""").fetchone()
                parent_range=con.execute(f"SELECT MIN({q(pk)}), MAX({q(pk)}), COUNT(DISTINCT {q(pk)}) FROM {pv}").fetchone()
                month_range=None
                if "MONTHS_BALANCE" in [x[0] for x in con.execute(f"DESCRIBE SELECT * FROM {q(cv)}").fetchall()]:
                    month_range=con.execute(f"""WITH p AS (SELECT DISTINCT {q(pk)} AS k FROM {pv})
                        SELECT MIN(c.MONTHS_BALANCE), MAX(c.MONTHS_BALANCE)
                        FROM {q(cv)} c LEFT JOIN p ON c.{q(ck)}=p.k
                        WHERE c.{q(ck)} IS NOT NULL AND p.k IS NULL""").fetchone()
                profile={"child_table":child,"parent_table":parent,"orphan_key_count":int(result[0] or 0),
                    "orphan_row_count":int(result[1] or 0),"orphan_key_min":result[2],"orphan_key_p25":result[4],
                    "orphan_key_median":result[5],"orphan_key_p75":result[6],"orphan_key_max":result[3],
                    "affected_rows_min_per_key":result[7],"affected_rows_median_per_key":result[8],
                    "affected_rows_max_per_key":result[9],"parent_key_min":parent_range[0],
                    "parent_key_max":parent_range[1],"parent_distinct_key_count":int(parent_range[2] or 0),
                    "orphan_month_min":month_range[0] if month_range else None,
                    "orphan_month_max":month_range[1] if month_range else None}
                orphan_profiles.append(profile)
                if parent=="previous_application.csv":
                    orphan_sets[child]=f"SELECT DISTINCT c.{q(ck)} AS k FROM {q(cv)} c LEFT JOIN (SELECT DISTINCT {q(pk)} AS k FROM {pv}) p ON c.{q(ck)}=p.k WHERE c.{q(ck)} IS NOT NULL AND p.k IS NULL"
            sibling_overlap=[]
            sibling_names=list(orphan_sets)
            for i,left in enumerate(sibling_names):
                for right in sibling_names[i+1:]:
                    n=con.execute(f"SELECT COUNT(*) FROM ({orphan_sets[left]}) a INNER JOIN ({orphan_sets[right]}) b USING(k)").fetchone()[0]
                    sibling_overlap.append({"left_table":left,"right_table":right,"shared_orphan_keys":int(n)})
            # Diagnose repeated instalment key groups without deleting or collapsing rows.
            inst=views["installments_payments.csv"]
            dup_summary=con.execute(f"""WITH g AS (
                SELECT SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER, COUNT(*) AS n
                FROM {q(inst)}
                GROUP BY ALL HAVING COUNT(*)>1
            )
            SELECT COUNT(*) AS duplicate_groups, SUM(n) AS rows_in_duplicate_groups,
                   SUM(n-1) AS excess_rows, MAX(n) AS max_rows_per_key,
                   COUNT(DISTINCT SK_ID_PREV) AS affected_previous_applications
            FROM g""").fetchone()
            duplicate_examples=con.execute(f"""SELECT SK_ID_PREV, NUM_INSTALMENT_VERSION,
                NUM_INSTALMENT_NUMBER, COUNT(*) AS rows_for_key
                FROM {q(inst)}
                GROUP BY ALL HAVING COUNT(*)>1
                ORDER BY rows_for_key DESC, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
                LIMIT 100""").fetchall()
            # Determine whether repeated schedule keys represent different payment events/amounts.
            duplicate_variation=con.execute(f"""WITH g AS (
                SELECT SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER,
                       COUNT(*) AS n,
                       COUNT(DISTINCT DAYS_ENTRY_PAYMENT) AS distinct_payment_dates,
                       COUNT(DISTINCT AMT_PAYMENT) AS distinct_payment_amounts,
                       COUNT(DISTINCT AMT_INSTALMENT) AS distinct_scheduled_amounts,
                       MIN(DAYS_ENTRY_PAYMENT) AS min_payment_day,
                       MAX(DAYS_ENTRY_PAYMENT) AS max_payment_day,
                       MIN(AMT_PAYMENT) AS min_payment_amount,
                       MAX(AMT_PAYMENT) AS max_payment_amount
                FROM {q(inst)}
                GROUP BY ALL HAVING COUNT(*)>1
            )
            SELECT COUNT(*) AS duplicate_groups,
                   COUNT(*) FILTER (WHERE distinct_payment_dates>1) AS groups_multiple_payment_dates,
                   COUNT(*) FILTER (WHERE distinct_payment_amounts>1) AS groups_multiple_payment_amounts,
                   COUNT(*) FILTER (WHERE distinct_scheduled_amounts>1) AS groups_multiple_scheduled_amounts,
                   COUNT(*) FILTER (WHERE distinct_payment_dates=1 AND distinct_payment_amounts=1 AND distinct_scheduled_amounts=1) AS groups_same_payment_fields
            FROM g""").fetchone()
            variation_samples=con.execute(f"""SELECT SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER,
                       COUNT(*) AS rows_for_key,
                       COUNT(DISTINCT DAYS_ENTRY_PAYMENT) AS distinct_payment_dates,
                       COUNT(DISTINCT AMT_PAYMENT) AS distinct_payment_amounts,
                       COUNT(DISTINCT AMT_INSTALMENT) AS distinct_scheduled_amounts,
                       MIN(DAYS_ENTRY_PAYMENT) AS min_payment_day, MAX(DAYS_ENTRY_PAYMENT) AS max_payment_day,
                       MIN(AMT_PAYMENT) AS min_payment_amount, MAX(AMT_PAYMENT) AS max_payment_amount
                FROM {q(inst)}
                GROUP BY ALL HAVING COUNT(*)>1
                ORDER BY rows_for_key DESC, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
                LIMIT 100""").fetchall()
            variation_columns=["SK_ID_PREV","NUM_INSTALMENT_VERSION","NUM_INSTALMENT_NUMBER","rows_for_key",
                "distinct_payment_dates","distinct_payment_amounts","distinct_scheduled_amounts",
                "min_payment_day","max_payment_day","min_payment_amount","max_payment_amount"]
            report={"run_id":run,"created_at_utc":datetime.now(timezone.utc).isoformat(),
              "foreign_key_checks":rel,"orphan_key_exports":orphan_exports,
              "orphan_key_profiles":orphan_profiles,"previous_application_child_orphan_overlap":sibling_overlap,
              "installments_duplicate_key_summary":dict(zip(
                ["duplicate_groups","rows_in_duplicate_groups","excess_rows","max_rows_per_key","affected_previous_applications"],
                [int(x) if x is not None else 0 for x in dup_summary])),
              "installments_duplicate_key_examples":[dict(zip(
                ["SK_ID_PREV","NUM_INSTALMENT_VERSION","NUM_INSTALMENT_NUMBER","rows_for_key"],x)) for x in duplicate_examples],
              "installments_duplicate_variation_summary":dict(zip(
                ["duplicate_groups","groups_multiple_payment_dates","groups_multiple_payment_amounts",
                 "groups_multiple_scheduled_amounts","groups_same_payment_fields"],
                [int(x) if x is not None else 0 for x in duplicate_variation])),
              "installments_duplicate_variation_examples":[dict(zip(variation_columns,x)) for x in variation_samples],
              "composite_key_checks":comp,
              "dictionary_columns":dict_cols,"dictionary_rows":len(dictionary),
              "dictionary_missingness_reconciliation":miss,
              "interpretation_note":"Structural missingness is a candidate classification based on explicit dictionary wording, not proof of mechanism. Confirm with cohort/eligibility analysis before transformations.",
              "cleaning_policy_status":"PROPOSED ONLY - no source or derived data modified"}
            outputs={
             "phase1_fk_reconciliation.csv":pl.DataFrame(rel),
             "phase1_composite_key_audit.csv":pl.DataFrame([{**x, "key_columns": json.dumps(x["key_columns"])} for x in comp]),
             "phase1_missingness_dictionary.csv":pl.DataFrame(miss),
             "phase1_dictionary.csv":pl.DataFrame(dictionary),
            }
            for name,frame in outputs.items():
                path=root/name; frame.write_csv(path)
                for prefix in (f"phase1-audit/followup/runs/{run}","phase1-audit/followup/latest"):
                    s3.upload_file(str(path),BUCKET,f"{prefix}/{name}",ExtraArgs={"ContentType":"text/csv"})
                    head=s3.head_object(Bucket=BUCKET,Key=f"{prefix}/{name}")
                    if int(head["ContentLength"])!=path.stat().st_size: raise RuntimeError("R2 verification failed "+name)
            # Upload detailed orphan-key exports.
            for name in [x["file"] for x in orphan_exports]:
                path=root/name
                for prefix in (f"phase1-audit/followup/runs/{run}","phase1-audit/followup/latest"):
                    s3.upload_file(str(path),BUCKET,f"{prefix}/{name}",ExtraArgs={"ContentType":"text/csv"})
                    if int(s3.head_object(Bucket=BUCKET,Key=f"{prefix}/{name}")["ContentLength"])!=path.stat().st_size:
                        raise RuntimeError("R2 orphan export verification failed "+name)
            jp=root/"phase1_followup_report.json"; jp.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
            for prefix in (f"phase1-audit/followup/runs/{run}","phase1-audit/followup/latest"):
                s3.upload_file(str(jp),BUCKET,f"{prefix}/phase1_followup_report.json",ExtraArgs={"ContentType":"application/json"})
                if int(s3.head_object(Bucket=BUCKET,Key=f"{prefix}/phase1_followup_report.json")["ContentLength"])!=jp.stat().st_size: raise RuntimeError("R2 JSON verification failed")
            print("FOREIGN_KEY_RECONCILIATION")
            for x in rel: print(json.dumps(x))
            print("ORPHAN_KEY_PROFILES")
            for x in orphan_profiles: print(json.dumps(x,default=str))
            print("PREVIOUS_APPLICATION_CHILD_ORPHAN_OVERLAP")
            for x in sibling_overlap: print(json.dumps(x))
            print("COMPOSITE_KEY_AUDIT")
            for x in comp: print(json.dumps(x))
            print("MISSINGNESS_DICTIONARY_SUMMARY",json.dumps({
              "dictionary_rows":len(dictionary),"matched_columns":sum(x["dictionary_matched"] for x in miss),
              "near_empty_columns":sum(x["near_empty_95pct"] for x in miss),
              "structural_candidates":sum(x["structural_missingness_candidate"] for x in miss)}))
            print("PHASE1_FOLLOWUP_SUCCESS",run)
        finally: con.close()
if __name__=="__main__": main()
