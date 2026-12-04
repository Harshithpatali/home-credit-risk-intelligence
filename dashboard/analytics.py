"""Load and summarize versioned SQL EDA and raw data-quality evidence."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ANALYTICS_DIR=Path(__file__).resolve().parents[1]/"artifacts"/"analytics"

def read_json(name:str)->dict:
 p=ANALYTICS_DIR/name
 if not p.exists(): return {}
 return json.loads(p.read_text(encoding="utf-8"))

def read_csv(name:str)->pd.DataFrame:
 p=ANALYTICS_DIR/name
 if not p.exists(): return pd.DataFrame()
 return pd.read_csv(p)

def load_analytics()->dict:
 return {
  "eda":read_json("eda_report.json"),
  "quality":read_json("phase1_data_quality_report.json"),
  "phase2f":read_json("phase2f_finalisation_report.json"),
  "missingness":read_csv("missingness.csv"),
  "associations":read_csv("univariate_target_associations.csv"),
  "categorical":read_json("categorical_risk_profiles.json"),
  "tables":read_csv("phase1_table_summary.csv"),
  "columns":read_csv("phase1_column_profile.csv"),
  "duplicates":read_csv("phase1_duplicate_audit.csv"),
  "sentinels":read_csv("phase1_sentinel_audit.csv"),
  "domains":read_csv("phase1_domain_checks.csv"),
  "foreign_keys":read_csv("phase1_foreign_key_audit.csv"),
  "integrity":read_csv("phase1_integrity.csv"),
 }

def quality_summary(data:dict)->dict:
 tables=data["tables"]; columns=data["columns"]; duplicates=data["duplicates"]
 quality=data["quality"]; integrity=data["integrity"]
 total_rows=int(tables["rows"].sum()) if not tables.empty and "rows" in tables else 0
 total_columns=int(tables["columns"].sum()) if not tables.empty and "columns" in tables else 0
 exact_dupes=int(duplicates.loc[duplicates.get("duplicate_definition",pd.Series(dtype=str))=="exact full-row duplicates","duplicate_rows"].fillna(0).sum()) if not duplicates.empty else 0
 source_checks=quality.get("source_integrity",[])
 passed=sum(bool(x.get("size_match") and x.get("sha256_match")) for x in source_checks)
 return {"tables":len(tables),"rows":total_rows,"columns":total_columns,
         "exact_duplicate_rows":exact_dupes,"integrity_passed":passed,
         "integrity_total":len(source_checks),"missing_profile_columns":len(columns)}
