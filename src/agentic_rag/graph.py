"""LangGraph multi-agent workflow over MCP tools, using Claude through the Anthropic SDK.

    router ──► docs_agent ──┐
       │                    ├──► synthesize ──► verify ──► END
       └────► sql_agent ────┘                    │
                 ▲                               │ not grounded (max 1 retry)
                 └───────────── back to router ◄─┘

* router      – structured output: which specialists does this question need?
* docs_agent  – tool loop over MCP `search_documents`
* sql_agent   – tool loop over MCP `list_tables`, `describe_table`, `run_sql`
* synthesize  – answer only from the gathered evidence, with [chunk_id] / [sql] citations
* verify      – structured output: is every claim supported by the evidence?
"""
from __future__ import annotations

import json
import operator
import time
from typing import Annotated, Any, Literal, TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph
from mcp.client.client import Client
from pydantic import BaseModel, Field

MODEL = "claude-opus-5-5"
BETAS = ["server-side-fallback-2026-07-01"]   # re-run on a fallback model if a request is refused
MAX_TOOL_TURNS = 8
DOC_TOOLS = {"search_documents"}
SQL_TOOLS = {"list_tables", "describe_table", "run_sql"}


class Route(BaseModel):
    needs_documents: bool = Field(description="True if answering needs facts from the Wikipedia passage corpus")
    needs_database: bool = Field(description="True if answering needs the Chinook music-store database")
    reason: str


class Verdict(BaseModel):
    grounded: bool = Field(description="True only if every factual claim is supported by the evidence")
    unsupported_claims: list[str]
    retry_hint: str = Field(description="What to look up again if not grounded; empty otherwise")


class State(TypedDict, total=False):
    question: str
    route: dict
    hint: str
    attempts: int
    evidence: Annotated[list[dict], operator.add]   # appended by both specialists
    answer: str
    verdict: dict
    trace: Annotated[list[dict], operator.add]


def _text(msg) -> str:
    return "".join(b.text for b in msg.content if b.type == "text").strip()


class Agents:
    def __init__(self, mcp: Client, client: anthropic.AsyncAnthropic | None = None, model: str = MODEL):
        self.mcp, self.model = mcp, model
        self.client = client or anthropic.AsyncAnthropic()
        self.tools: dict[str, dict] = {}
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    async def load_tools(self) -> None:
        for t in (await self.mcp.list_tools()).tools:
            self.tools[t.name] = {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}

    def _count(self, msg) -> None:
        self.usage["calls"] += 1
        self.usage["input_tokens"] += msg.usage.input_tokens
        self.usage["output_tokens"] += msg.usage.output_tokens

    async def _parse(self, system: str, prompt: str, schema: type[BaseModel], effort: str = "low"):
        msg = await self.client.beta.messages.parse(
            model=self.model, max_tokens=4000, betas=BETAS, fallbacks="default",
            output_config={"effort": effort}, output_format=schema, system=system,
            messages=[{"role": "user", "content": prompt}])
        self._count(msg)
        if msg.stop_reason == "refusal" or msg.parsed_output is None:
            raise RuntimeError(f"structured call failed: stop_reason={msg.stop_reason}")
        return msg.parsed_output

    async def _tool_loop(self, system: str, prompt: str, names: set[str], source: str) -> tuple[str, list[dict]]:
        """Manual agent loop: Claude calls MCP tools until it writes its findings."""
        tools = [self.tools[n] for n in sorted(names)]
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        evidence: list[dict] = []
        for _ in range(MAX_TOOL_TURNS):
            msg = await self.client.beta.messages.create(
                model=self.model, max_tokens=16000, betas=BETAS, fallbacks="default",
                output_config={"effort": "medium"}, system=system, tools=tools, messages=messages)
            self._count(msg)
            if msg.stop_reason == "refusal":
                return "The request was declined.", evidence
            messages.append({"role": "assistant", "content": msg.content})   # keep thinking blocks intact
            calls = [b for b in msg.content if b.type == "tool_use"]
            if msg.stop_reason == "pause_turn":
                continue
            if not calls:
                return _text(msg), evidence
            results = []
            for call in calls:
                res = await self.mcp.call_tool(call.name, dict(call.input))
                out = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": out or "(empty)",
                                "is_error": bool(res.is_error)})
                if not res.is_error:
                    evidence.append({"source": source, "tool": call.name, "input": dict(call.input),
                                     "output": out[:6000]})
            messages.append({"role": "user", "content": results})           # all results in one message
        return "Stopped: tool-call budget reached before a final answer.", evidence

    # ---- graph nodes -------------------------------------------------------------------------
    async def router(self, s: State) -> dict:
        r = await self._parse(
            "You route questions to specialists. Documents: a Wikipedia passage corpus (history, science, "
            "sports, places, people). Database: the Chinook music store (artists, albums, tracks, genres, "
            "customers, invoices, employees). Pick every specialist the question needs.",
            s["question"] + (f"\n\nPrevious attempt was not grounded. Hint: {s['hint']}" if s.get("hint") else ""),
            Route)
        if not (r.needs_documents or r.needs_database):
            r.needs_documents = True
        return {"route": r.model_dump(), "attempts": s.get("attempts", 0) + 1,
                "trace": [{"node": "router", **r.model_dump()}]}

    async def docs_agent(self, s: State) -> dict:
        t = time.perf_counter()
        notes, ev = await self._tool_loop(
            "You research questions in a document corpus with search_documents. Rewrite the query and search "
            "again if results miss. Report findings as short bullet points, each ending with its [chunk_id]. "
            "If the corpus does not contain the answer, say so.",
            f"Question: {s['question']}" + (f"\nFocus: {s['hint']}" if s.get("hint") else ""),
            DOC_TOOLS, "documents")
        return {"evidence": ev + [{"source": "documents", "tool": "notes", "output": notes}],
                "trace": [{"node": "docs_agent", "tool_calls": len(ev), "secs": round(time.perf_counter() - t, 1)}]}

    async def sql_agent(self, s: State) -> dict:
        t = time.perf_counter()
        notes, ev = await self._tool_loop(
            "You answer questions from a read-only SQLite database. Inspect tables with list_tables and "
            "describe_table before writing SQL; use run_sql for one SELECT at a time and fix errors you get "
            "back. Report the final numbers or rows and the SQL that produced them, tagged [sql].",
            f"Question: {s['question']}" + (f"\nFocus: {s['hint']}" if s.get("hint") else ""),
            SQL_TOOLS, "database")
        return {"evidence": ev + [{"source": "database", "tool": "notes", "output": notes}],
                "trace": [{"node": "sql_agent", "tool_calls": len(ev), "secs": round(time.perf_counter() - t, 1)}]}

    async def synthesize(self, s: State) -> dict:
        msg = await self.client.beta.messages.create(
            model=self.model, max_tokens=4000, betas=BETAS, fallbacks="default",
            output_config={"effort": "low"},
            system="Answer the question using ONLY the evidence. Be concise: the direct answer first, then one "
                   "or two supporting sentences. Cite every fact with its [chunk_id] or [sql]. If the evidence "
                   "does not answer the question, say exactly what is missing.",
            messages=[{"role": "user", "content": f"Question: {s['question']}\n\nEvidence:\n"
                       + json.dumps(s.get("evidence", []), default=str)[:60000]}])
        self._count(msg)
        return {"answer": _text(msg), "trace": [{"node": "synthesize"}]}

    async def verify(self, s: State) -> dict:
        v = await self._parse(
            "You check answers for hallucination. Mark grounded=false if any factual claim, number or "
            "citation in the answer is not supported by the evidence.",
            f"Question: {s['question']}\n\nAnswer:\n{s['answer']}\n\nEvidence:\n"
            + json.dumps(s.get("evidence", []), default=str)[:60000], Verdict)
        return {"verdict": v.model_dump(), "hint": v.retry_hint, "trace": [{"node": "verify", **v.model_dump()}]}


def build_graph(agents: Agents):
    g = StateGraph(State)
    for name in ("router", "docs_agent", "sql_agent", "synthesize", "verify"):
        g.add_node(name, getattr(agents, name))
    g.add_edge(START, "router")

    def fan_out(s: State) -> list[str]:
        r = s["route"]
        return [n for n, on in (("docs_agent", r["needs_documents"]), ("sql_agent", r["needs_database"])) if on]

    g.add_conditional_edges("router", fan_out, ["docs_agent", "sql_agent"])
    g.add_edge("docs_agent", "synthesize")
    g.add_edge("sql_agent", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", lambda s: "router" if not s["verdict"]["grounded"] and s["attempts"] < 2
                            else END, ["router", END])
    return g.compile()


async def ask(question: str, client: anthropic.AsyncAnthropic | None = None) -> dict:
    from .mcp_server import server
    async with Client(server) as mcp:
        agents = Agents(mcp, client)
        await agents.load_tools()
        t = time.perf_counter()
        out = await build_graph(agents).ainvoke({"question": question, "evidence": [], "trace": []})
        return {"question": question, "answer": out.get("answer", ""), "grounded": out["verdict"]["grounded"],
                "route": out["route"], "attempts": out["attempts"], "trace": out["trace"],
                "usage": agents.usage, "seconds": round(time.perf_counter() - t, 1)}


if __name__ == "__main__":
    import asyncio
    import sys
    print(json.dumps(asyncio.run(ask(" ".join(sys.argv[1:]) or "Which artist has the most tracks?")), indent=2))
