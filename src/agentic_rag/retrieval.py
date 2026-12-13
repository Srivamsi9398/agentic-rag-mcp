"""Corpus building, FAISS + BM25 indexes, hybrid retrieval and cross-encoder re-ranking."""
from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
INDEX = DATA / "index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge query instruction
CHUNK_WORDS, CHUNK_OVERLAP = 120, 30

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def chunk(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[tuple[int, str]]:
    """Word-window chunks with overlap; returns (start_word, text) so answers can be traced back."""
    words = text.split()
    if len(words) <= size:
        return [(0, text)]
    step = size - overlap
    return [(i, " ".join(words[i:i + size])) for i in range(0, max(len(words) - overlap, 1), step)]


def build_corpus() -> pd.DataFrame:
    """SQuAD validation passages (have labelled questions) + SQuAD train passages as distractors."""
    from datasets import load_dataset
    val = pd.read_parquet(DATA / "squad_validation.parquet")
    train = load_dataset("rajpurkar/squad", split="train").to_pandas()
    docs = pd.concat([val[["title", "context"]], train[["title", "context"]]]).drop_duplicates("context")
    docs = docs.reset_index(drop=True)
    docs["doc_id"] = ["d%05d" % i for i in range(len(docs))]
    rows = [{"chunk_id": f"{d.doc_id}-{start}", "doc_id": d.doc_id, "title": d.title.replace("_", " "),
             "text": text} for d in docs.itertuples() for start, text in chunk(d.context)]
    return pd.DataFrame(rows), docs


def build_index(batch_size: int = 128) -> dict:
    from sentence_transformers import SentenceTransformer
    INDEX.mkdir(parents=True, exist_ok=True)
    chunks, docs = build_corpus()
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([f"{t}. {x}" for t, x in zip(chunks.title, chunks.text)], batch_size=batch_size,
                       normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])          # exact cosine (normalized vectors)
    index.add(emb)
    faiss.write_index(index, str(INDEX / "chunks.faiss"))
    chunks.to_parquet(INDEX / "chunks.parquet")
    docs[["doc_id", "title", "context"]].to_parquet(INDEX / "docs.parquet")
    stats = {"documents": len(docs), "chunks": len(chunks), "dim": int(emb.shape[1]), "model": EMBED_MODEL}
    (INDEX / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


class Retriever:
    """dense (FAISS) · bm25 · hybrid (reciprocal-rank fusion) · hybrid + cross-encoder rerank."""

    def __init__(self, index_dir: Path = INDEX):
        self.chunks = pd.read_parquet(index_dir / "chunks.parquet")
        self.index = faiss.read_index(str(index_dir / "chunks.faiss"))

    @cached_property
    def embedder(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL)

    @cached_property
    def bm25(self) -> BM25Okapi:
        return BM25Okapi([tokenize(f"{t} {x}") for t, x in zip(self.chunks.title, self.chunks.text)])

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANK_MODEL)

    def dense(self, queries: list[str], k: int) -> list[list[int]]:
        q = self.embedder.encode([QUERY_PREFIX + x for x in queries], normalize_embeddings=True,
                                 convert_to_numpy=True, batch_size=128).astype("float32")
        return self.index.search(q, k)[1].tolist()

    def sparse(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argpartition(-scores, k)[:k]
        return top[np.argsort(-scores[top])].tolist()

    @staticmethod
    def rrf(*rankings: list[int], k: int, c: int = 60) -> list[int]:
        score: dict[int, float] = {}
        for ranking in rankings:
            for r, i in enumerate(ranking):
                score[i] = score.get(i, 0.0) + 1.0 / (c + r + 1)
        return sorted(score, key=score.get, reverse=True)[:k]

    def hybrid(self, query: str, k: int, pool: int = 50, dense_ids: list[int] | None = None) -> list[int]:
        d = dense_ids if dense_ids is not None else self.dense([query], pool)[0]
        return self.rrf(d[:pool], self.sparse(query, pool), k=k)

    def rerank(self, query: str, ids: list[int], k: int) -> list[int]:
        pairs = [(query, f"{self.chunks.title.iat[i]}. {self.chunks.text.iat[i]}") for i in ids]
        scores = self.reranker.predict(pairs, batch_size=64)
        return [ids[j] for j in np.argsort(-np.asarray(scores))[:k]]

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> list[dict]:
        if mode == "dense":
            ids = self.dense([query], k)[0]
        elif mode == "bm25":
            ids = self.sparse(query, k)
        elif mode == "hybrid":
            ids = self.hybrid(query, k)
        else:
            ids = self.rerank(query, self.hybrid(query, 30), k)
        rows = self.chunks.iloc[ids]
        return [{"chunk_id": r.chunk_id, "doc_id": r.doc_id, "title": r.title, "text": r.text}
                for r in rows.itertuples()]
