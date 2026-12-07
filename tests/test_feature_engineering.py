import duckdb

from scripts.feature_engineering import (
    assert_no_identifier_derived_features,
    identifier_derived_features,
    is_identifier_aggregate_feature,
    is_identifier_column,
    numeric_columns_to_aggregate,
)



def test_final_feature_schema_audit_rejects_identifier_derived_columns():
    leaked = identifier_derived_features([
        "AMT_CREDIT",
        "credit_card_balance_sk_id_curr_1_mean",
        "bureau_sk_id_bureau_sum",
    ])
    assert leaked == [
        "bureau_sk_id_bureau_sum",
        "credit_card_balance_sk_id_curr_1_mean",
    ]
    try:
        assert_no_identifier_derived_features(
            ["AMT_CREDIT", "installments_payments_sk_id_curr_1_max"],
            "final training feature schema",
        )
    except RuntimeError as exc:
        assert "final training feature schema" in str(exc)
        assert "installments_payments_sk_id_curr_1_max" in str(exc)
    else:
        raise AssertionError("Identifier-derived model feature was not rejected")


def test_final_feature_schema_audit_allows_legitimate_id_named_application_feature():
    assert identifier_derived_features([
        "DAYS_ID_PUBLISH",
        "DAYS_BIRTH",
        "AMT_CREDIT",
    ]) == []
    assert_no_identifier_derived_features(
        ["DAYS_ID_PUBLISH", "DAYS_BIRTH", "AMT_CREDIT"],
        "final test feature schema",
    )

def test_identifier_detection_catches_duckdb_numeric_collision_suffixes():
    assert is_identifier_column("SK_ID_CURR")
    assert is_identifier_column("SK_ID_CURR_1")
    assert is_identifier_column("sk_id_bureau_2")
    assert is_identifier_column("SK_ID_PREV_12")
    assert is_identifier_column("SK_ID_1")


def test_identifier_detection_does_not_remove_legitimate_application_fields():
    assert not is_identifier_column("DAYS_ID_PUBLISH")
    assert not is_identifier_column("DAYS_BIRTH")
    assert not is_identifier_column("AMT_CREDIT")


def test_identifier_derived_history_statistics_are_rejected():
    assert is_identifier_aggregate_feature("credit_card_balance_sk_id_curr_1_mean")
    assert is_identifier_aggregate_feature("installments_payments_sk_id_curr_min")
    assert is_identifier_aggregate_feature("bureau_sk_id_bureau_2_max")
    assert not is_identifier_aggregate_feature("bureau_amt_credit_mean")
    assert not is_identifier_aggregate_feature("days_id_publish")


def test_numeric_aggregate_selector_excludes_only_identifier_keys():
    schema = [
        ("SK_ID_CURR", "BIGINT"),
        ("SK_ID_CURR_1", "BIGINT"),
        ("SK_ID_BUREAU_2", "BIGINT"),
        ("DAYS_ID_PUBLISH", "BIGINT"),
        ("AMT_CREDIT", "DOUBLE"),
        ("NAME_CONTRACT_TYPE", "VARCHAR"),
    ]
    selected = numeric_columns_to_aggregate(schema)
    assert selected == [
        ("DAYS_ID_PUBLISH", "BIGINT"),
        ("AMT_CREDIT", "DOUBLE"),
    ]


def test_customer_history_projection_keeps_one_applicant_key_and_no_duplicate_id():
    con = duckdb.connect(":memory:")
    try:
        con.execute("""
            CREATE TABLE previous_application (
                SK_ID_PREV BIGINT,
                SK_ID_CURR BIGINT
            )
        """)
        con.execute("""
            CREATE TABLE credit_card_balance (
                SK_ID_PREV BIGINT,
                SK_ID_CURR BIGINT,
                AMT_BALANCE DOUBLE
            )
        """)
        con.execute("INSERT INTO previous_application VALUES (10, 1001)")
        con.execute("INSERT INTO credit_card_balance VALUES (10, 1001, 12.5)")
        con.execute("""
            CREATE VIEW credit_card_customer AS
            SELECT p.SK_ID_CURR, c.* EXCLUDE (SK_ID_PREV, SK_ID_CURR)
            FROM credit_card_balance c
            INNER JOIN (
                SELECT DISTINCT SK_ID_PREV, SK_ID_CURR
                FROM previous_application
            ) p USING (SK_ID_PREV)
        """)
        columns = [
            row[0] for row in con.execute(
                "DESCRIBE SELECT * FROM credit_card_customer"
            ).fetchall()
        ]
        assert columns == ["SK_ID_CURR", "AMT_BALANCE"]
        assert "SK_ID_CURR_1" not in columns
    finally:
        con.close()
