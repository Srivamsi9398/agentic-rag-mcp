import pytest

from agentic_rag.sql_tools import UnsafeSQL, check_sql, describe_table, list_tables, run_sql


@pytest.mark.parametrize("sql", [
    "DROP TABLE Artist", "DELETE FROM Track", "UPDATE Track SET Name='x'",
    "SELECT 1; DROP TABLE Artist", "PRAGMA writable_schema=1", "ATTACH 'x.db' AS x", "",
    "WITH x AS (SELECT 1) DELETE FROM Track",
])
def test_rejects_unsafe(sql):
    with pytest.raises(UnsafeSQL):
        check_sql(sql)


def test_allows_select_with_semicolon_in_string_and_comments():
    assert check_sql("-- top artists\nSELECT Name FROM Artist WHERE Name = 'a;b';")


def test_run_sql_and_row_cap():
    r = run_sql("SELECT TrackId FROM Track")
    assert r["columns"] == ["TrackId"] and len(r["rows"]) == 200 and r["truncated"]


def test_database_is_physically_read_only():
    from agentic_rag.sql_tools import connect
    with pytest.raises(Exception):
        connect().execute("CREATE TABLE t(x)")


def test_schema_tools():
    assert "Track" in list_tables()
    d = describe_table("Track")
    assert d["rows"] == 3503 and any(fk["references"].startswith("Album") for fk in d["foreign_keys"])
    with pytest.raises(UnsafeSQL):
        describe_table("Track; DROP TABLE Artist")
