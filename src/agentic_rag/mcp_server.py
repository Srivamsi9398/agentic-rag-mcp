"""MCP tool server: document search (hybrid + rerank over FAISS/BM25) and read-only SQL.

Run standalone over stdio (e.g. for Claude Desktop / Claude Code):  python -m agentic_rag.mcp_server
The LangGraph agents connect to the same server object in-process.
"""
from __future__ import annotations

import json
from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from . import sql_tools
from .retrieval import Retriever

server = MCPServer("knowledge-tools", instructions=(
    "search_documents finds Wikipedia passages (cite their chunk_id). "
    "list_tables / describe_table / run_sql query a read-only music-store database (Chinook)."))


@lru_cache(maxsize=1)
def retriever() -> Retriever:
    return Retriever()


@server.tool()
def search_documents(query: str, k: int = 5) -> str:
    """Search the document corpus (hybrid BM25 + dense retrieval, cross-encoder re-ranked).
    Returns up to k passages as JSON with chunk_id, title and text. Cite chunk_id in answers."""
    k = max(1, min(int(k), 10))
    return json.dumps(retriever().search(query, k=k))


@server.tool()
def list_tables() -> str:
    """List the tables in the read-only Chinook music-store database."""
    return json.dumps(sql_tools.list_tables())


@server.tool()
def describe_table(table: str) -> str:
    """Columns, types, primary/foreign keys, row count and 3 sample rows for one table."""
    return json.dumps(sql_tools.describe_table(table), default=str)


@server.tool()
def run_sql(sql: str) -> str:
    """Run ONE read-only SQLite SELECT/WITH query (max 200 rows, 3 s budget). Returns columns + rows as JSON."""
    return json.dumps(sql_tools.run_sql(sql), default=str)


if __name__ == "__main__":
    server.run("stdio")
