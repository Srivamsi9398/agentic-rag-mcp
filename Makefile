PY ?= .venv/bin/python
export PYTHONPATH := src
export TOKENIZERS_PARALLELISM := false
export HF_HUB_DISABLE_PROGRESS_BARS := 1

setup:        ## venv + deps + data (Chinook DB, SQuAD)
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
	mkdir -p data && curl -sL -o data/chinook.sqlite https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite
	$(PY) -c "from datasets import load_dataset; load_dataset('rajpurkar/squad', split='validation').to_parquet('data/squad_validation.parquet')"
index:        ## chunk + embed ~21K passages into FAISS (~2 min on Apple M3)
	$(PY) -c "from agentic_rag.retrieval import build_index; print(build_index())"
eval-retrieval:   ## Recall@k / MRR for dense, BM25, hybrid, hybrid+rerank (no LLM)
	$(PY) scripts/eval_retrieval.py --n 2000
golden:
	$(PY) evals/build_golden.py
eval-agent:   ## end-to-end agent eval on 24 golden questions (calls Claude)
	$(PY) evals/run_agent_eval.py
ask:          ## make ask Q="Which artist has the most tracks?"
	$(PY) -m agentic_rag.graph "$(Q)"
serve:
	$(PY) -m uvicorn agentic_rag.api:app --port 8000
mcp:          ## run the MCP server over stdio (Claude Desktop / Claude Code)
	$(PY) -m agentic_rag.mcp_server
test:
	$(PY) -m pytest -q
