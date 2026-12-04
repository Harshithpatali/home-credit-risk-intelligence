import pandas as pd
from dashboard.analytics import quality_summary

def test_quality_summary_aggregates_audit_evidence():
    data={
      "tables":pd.DataFrame({"rows":[100,200],"columns":[5,8]}),
      "duplicates":pd.DataFrame({"duplicate_definition":["exact full-row duplicates","duplicate primary-key rows"],"duplicate_rows":[2,7]}),
      "quality":{"source_integrity":[{"size_match":True,"sha256_match":True},{"size_match":True,"sha256_match":False}]},
      "columns":pd.DataFrame({"column":["a","b"]}),
    }
    result=quality_summary(data)
    assert result["tables"]==2
    assert result["rows"]==300
    assert result["columns"]==13
    assert result["exact_duplicate_rows"]==2
    assert result["integrity_passed"]==1
    assert result["integrity_total"]==2
