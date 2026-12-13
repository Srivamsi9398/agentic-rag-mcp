"""Read-only SQL access for agents. Three independent guards:
1. the database is opened read-only (SQLite URI mode=ro) with PRAGMA query_only;
2. only a single SELECT / WITH statement is accepted;
3. results are capped in rows and the query is interrupted after a time budget.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

DB = Path(__file__).resolve().parents[2] / "data" / "chinook.sqlite"
MAX_ROWS = 200
TIME_BUDGET_S = 3.0


class UnsafeSQL(ValueError):
    pass


def _strip(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return sql.strip().rstrip(";").strip()


def check_sql(sql: str) -> str:
    s = _strip(sql)
    if not s:
        raise UnsafeSQL("empty query")
    if ";" in re.sub(r"'(?:[^']|'')*'", "''", s):
        raise UnsafeSQL("only one statement is allowed")
    if not re.match(r"(?is)^(select|with)\b", s):
        raise UnsafeSQL("only SELECT / WITH queries are allowed")
    if re.search(r"(?i)\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b",
                 re.sub(r"'(?:[^']|'')*'", "''", s)):
        raise UnsafeSQL("write or admin keywords are not allowed")
    return s


def connect(db: Path = DB) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    return con


def run_sql(sql: str, db: Path = DB) -> dict:
    s = check_sql(sql)
    con = connect(db)
    deadline = time.monotonic() + TIME_BUDGET_S
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = con.execute(s)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except sqlite3.OperationalError as e:
        raise UnsafeSQL("query timed out" if "interrupted" in str(e) else str(e)) from e
    finally:
        con.close()
    return {"columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]], "truncated": len(rows) > MAX_ROWS}


def list_tables(db: Path = DB) -> list[str]:
    con = connect(db)
    try:
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    finally:
        con.close()


def describe_table(table: str, db: Path = DB) -> dict:
    if table not in list_tables(db):
        raise UnsafeSQL(f"unknown table {table!r}")
    con = connect(db)
    try:
        cols = [{"name": r[1], "type": r[2], "pk": bool(r[5])} for r in con.execute(f'PRAGMA table_info("{table}")')]
        fks = [{"column": r[3], "references": f"{r[2]}.{r[4]}"} for r in con.execute(f'PRAGMA foreign_key_list("{table}")')]
        sample = con.execute(f'SELECT * FROM "{table}" LIMIT 3').fetchall()
        count = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    finally:
        con.close()
    return {"table": table, "rows": count, "columns": cols, "foreign_keys": fks, "sample": [list(r) for r in sample]}
