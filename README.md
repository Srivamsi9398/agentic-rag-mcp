# Agentic RAG over MCP

A LangGraph multi-agent system that answers questions from **documents** and a **SQL database**. Its tools are served over the **Model Context Protocol (MCP)**, and Claude is called through the Anthropic SDK. Every answer is cited and then checked by a grounding verifier before it's returned.

The retrieval layer is benchmarked on 2,000 labelled questions: **hybrid search + cross-encoder re-ranking lifts Recall@1 from 55% (dense only) to 86%.**

## Results — retrieval

Corpus: 20,958 Wikipedia passages (SQuAD v1.1 validation + train as distractors) → 30,249 chunks of 120 words with a 30-word overlap, embedded with `bge-small-en-v1.5` into a FAISS index. Each of the 2,000 sampled questions has one gold passage; a hit = a retrieved chunk comes from it.

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 | ms / query |
|---|---|---|---|---|---|
| Dense (bge-small + FAISS) | 0.549 | 0.780 | 0.840 | 0.646 | 0.6 |
| BM25 | 0.694 | 0.863 | 0.893 | 0.766 | 46.8 |
| Hybrid (reciprocal-rank fusion) | 0.677 | 0.879 | 0.927 | 0.764 | 47.4 |
| **Hybrid + cross-encoder re-rank** | **0.856** | **0.952** | **0.962** | **0.899** | 106.8 |

Measured on an Apple M3 Pro (`make eval-retrieval`, full output in `reports/retrieval.json`).

What this shows:
- **BM25 beats dense retrieval here.** SQuAD questions reuse the passage's own words, so exact terms matter, and a small embedding model alone loses to keyword search.
- **Fusion mostly improves recall depth** (Recall@10 0.84 → 0.93). The **cross-encoder** then fixes the ordering (Recall@1 0.68 → 0.86), at ~60 ms per query to re-score 30 candidates on CPU/MPS.
- That's why the agent's `search_documents` tool uses hybrid + rerank by default.

## Architecture

```mermaid
flowchart LR
  Q[question] --> R[router<br/>structured output]
  R -->|needs documents| D[docs agent]
  R -->|needs database| S[SQL agent]
  D --> SY[synthesize<br/>cited answer]
  S --> SY
  SY --> V[verify<br/>grounded?]
  V -->|no, 1 retry with hint| R
  V -->|yes| A[answer]
  D <-->|MCP| T1[search_documents<br/>FAISS + BM25 + rerank]
  S <-->|MCP| T2[list_tables · describe_table · run_sql<br/>read-only Chinook DB]
```

| Piece | File | Notes |
|---|---|---|
| MCP server | `mcp_server.py` | 4 tools on the MCP Python SDK 2.x (`MCPServer`). Runs over stdio for Claude Desktop / Claude Code, or in-process for the agents. |
| Agents | `graph.py` | LangGraph `StateGraph`. The router and verifier use structured outputs (Pydantic). The specialists run a manual tool loop over MCP. The docs agent only sees the search tool and the SQL agent only sees the SQL tools. If both are needed, they run in parallel. |
| Retrieval | `retrieval.py` | Word-window chunking, FAISS `IndexFlatIP` (cosine), BM25, RRF fusion, `ms-marco-MiniLM-L-6-v2` cross-encoder. |
| SQL safety | `sql_tools.py` | Three independent guards: the DB is opened read-only (`mode=ro` + `query_only`); only a single `SELECT`/`WITH` statement is allowed, with write/admin keywords rejected; and results are capped at 200 rows and stopped after a 3 s time budget. |
| Model calls | `graph.py` | `claude-opus-5-5` with adaptive thinking and a set effort per step (low for routing/verifying, medium for tool use). Server-side fallback is turned on if a request is refused. Thinking blocks are passed back unchanged. Token usage is tracked per question. |
| API | `api.py` | FastAPI `POST /ask` → answer, grounding verdict, route, per-node trace, token usage. |

## Run it

```bash
make setup && make index            # deps, Chinook DB, SQuAD; build the FAISS index
make eval-retrieval                 # the table above (no LLM needed)
make test                           # 18 tests, offline

# Claude calls need credentials:
ant auth login                      # or: export ANTHROPIC_API_KEY=...
make ask Q="Which genre has the most tracks?"
make eval-agent                     # 24-question end-to-end eval, fails below 80% accuracy
make serve                          # http://localhost:8000/docs
```

Use the tools from Claude Desktop or Claude Code by registering `python -m agentic_rag.mcp_server` as a stdio MCP server.

## Evaluation

- **Retrieval** (`scripts/eval_retrieval.py`): Recall@k and MRR against SQuAD's gold passages. No LLM, fully reproducible.
- **End-to-end agent** (`evals/`): a 24-question golden set: 12 database questions, with answers computed by reference SQL in `build_golden.py`, plus 12 document questions with SQuAD's human answers. Questions that contain their own answer are dropped. `run_agent_eval.py` reports answer accuracy (strict normalized match), route accuracy, grounded rate, latency and tokens. It exits non-zero below `--min-accuracy`, so it works as a regression gate on prompt or model changes.
- **Tests** (`tests/`, 18): the SQL guard (8 injection and write attempts are rejected, and the DB can't be written even directly), chunking and RRF, the MCP server over the in-memory transport, and the **full graph run against a scripted fake Claude client**. That last test asserts routing, tool isolation per agent, tool-result threading, the evidence reaching the verifier, and the model/fallback settings on every call.

## Limits

- The agent eval needs API credentials and costs tokens, so CI runs the offline tests only.
- Exact-match scoring undercounts correct paraphrases (e.g. "1754 to 1763" vs. gold "1754–1763"). Accuracy is a floor, not a ceiling.
- `IndexFlatIP` is exact search, which is fine at 30K chunks. At millions of chunks it would move to IVF/HNSW.
