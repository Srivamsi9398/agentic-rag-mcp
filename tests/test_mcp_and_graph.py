"""MCP server over the in-memory transport + the full LangGraph flow with a scripted fake Claude."""
import json
from types import SimpleNamespace as NS

import pytest
from mcp.client.client import Client

from agentic_rag.graph import Agents, Route, Verdict, build_graph
from agentic_rag.mcp_server import server

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_mcp_tools_listed_and_sql_guarded():
    async with Client(server) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert names == {"search_documents", "list_tables", "describe_table", "run_sql"}
        ok = await c.call_tool("run_sql", {"sql": "SELECT COUNT(*) AS n FROM Artist"})
        assert not ok.is_error and json.loads(ok.content[0].text)["rows"] == [[275]]
        bad = await c.call_tool("run_sql", {"sql": "DROP TABLE Artist"})
        assert bad.is_error


def _msg(content, stop="end_turn"):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=10, output_tokens=5))


class FakeMessages:
    """Scripted stand-in for client.beta.messages: router -> sql tool call -> notes -> answer -> verify."""
    def __init__(self):
        self.create_calls = []

    async def parse(self, *, output_format, messages, **kw):
        if output_format is Route:
            out = Route(needs_documents=False, needs_database=True, reason="counting rows")
        else:
            assert "275" in messages[0]["content"]          # the verifier sees the real tool output
            out = Verdict(grounded=True, unsupported_claims=[], retry_hint="")
        return NS(parsed_output=out, stop_reason="end_turn", usage=NS(input_tokens=1, output_tokens=1))

    async def create(self, *, messages, tools=None, **kw):
        self.create_calls.append(kw | {"tools": tools})
        if tools and len(messages) == 1:
            return _msg([NS(type="tool_use", id="t1", name="run_sql",
                            input={"sql": "SELECT COUNT(*) FROM Artist"})], "tool_use")
        if tools:
            assert messages[-1]["content"][0]["type"] == "tool_result"
            return _msg([NS(type="text", text="There are 275 artists [sql].")])
        return _msg([NS(type="text", text="275 artists [sql].")])


async def test_graph_routes_to_sql_and_grounds_answer():
    fake = FakeMessages()
    async with Client(server) as c:
        agents = Agents(c, client=NS(beta=NS(messages=fake)))
        await agents.load_tools()
        out = await build_graph(agents).ainvoke({"question": "How many artists?", "evidence": [], "trace": []})
    assert out["answer"] == "275 artists [sql]." and out["verdict"]["grounded"]
    assert [t["node"] for t in out["trace"]] == ["router", "sql_agent", "synthesize", "verify"]
    tool_names = {t["name"] for t in fake.create_calls[0]["tools"]}
    assert tool_names == {"list_tables", "describe_table", "run_sql"}     # sql agent can't search docs
    assert all(c["model"] == "claude-opus-5-5" and c["fallbacks"] == "default" for c in fake.create_calls)
