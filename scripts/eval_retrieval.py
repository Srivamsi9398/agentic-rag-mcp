"""Retrieval benchmark: every SQuAD validation question has a known gold passage.

Hit = any retrieved chunk comes from the gold passage. Reports Recall@1/5/10, MRR@10, latency.
Usage: python scripts/eval_retrieval.py [--n 2000]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_rag.retrieval import DATA, INDEX, Retriever  # noqa: E402


def metrics(ranked_docs: list[list[str]], gold: list[str]) -> dict:
    ranks = [next((r + 1 for r, d in enumerate(docs) if d == g), None) for docs, g in zip(ranked_docs, gold)]
    out = {f"recall@{k}": round(float(np.mean([r is not None and r <= k for r in ranks])), 4) for k in (1, 5, 10)}
    out["mrr@10"] = round(float(np.mean([1 / r if r and r <= 10 else 0 for r in ranks])), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    val = pd.read_parquet(DATA / "squad_validation.parquet").sample(a.n, random_state=42)
    docs = pd.read_parquet(INDEX / "docs.parquet")
    gold = val.context.map(dict(zip(docs.context, docs.doc_id))).tolist()
    qs = val.question.tolist()
    r = Retriever()
    chunk_doc = r.chunks.doc_id.to_numpy()
    _ = r.bm25, r.embedder, r.reranker                       # load once, outside the timers
    res = {}

    t = time.perf_counter(); dense = r.dense(qs, 50); td = time.perf_counter() - t
    res["dense (bge-small + FAISS)"] = {**metrics([list(chunk_doc[i[:10]]) for i in dense], gold),
                                        "ms_per_query": round(1000 * td / len(qs), 2)}
    t = time.perf_counter(); sparse = [r.sparse(q, 50) for q in qs]; ts = time.perf_counter() - t
    res["bm25"] = {**metrics([list(chunk_doc[i[:10]]) for i in sparse], gold),
                   "ms_per_query": round(1000 * ts / len(qs), 2)}
    hyb = [r.rrf(d, s, k=30) for d, s in zip(dense, sparse)]
    res["hybrid (RRF)"] = {**metrics([list(chunk_doc[i[:10]]) for i in hyb], gold),
                           "ms_per_query": round(1000 * (td + ts) / len(qs), 2)}
    t = time.perf_counter(); rr = [r.rerank(q, h, 10) for q, h in zip(qs, hyb)]; tr = time.perf_counter() - t
    res["hybrid + cross-encoder rerank"] = {**metrics([list(chunk_doc[i]) for i in rr], gold),
                                            "ms_per_query": round(1000 * (td + ts + tr) / len(qs), 2)}
    out = {"questions": len(qs), "corpus": json.loads((INDEX / "stats.json").read_text()), "results": res}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/retrieval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
