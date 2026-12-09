"""Production-shaped document search: permission filter → hybrid → re-rank → threshold."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, load_corpus
from .retrievers import BM25, Dense, Reranker, allowed_indices, rrf

# Re-ranker logit below which we answer "not found". Calibrated on
# data/eval/retrieval_eval.jsonl: in-scope top-1 >= 4.5, out-of-scope <= -8.3.
RERANK_MIN_SCORE = 0.0
DOC_TYPES = {"contract": "supplier_contract", "policy": "finance_policy"}


@dataclass
class Hit:
    chunk: Chunk
    score: float


class DocSearcher:
    def __init__(self, data_dir: str | Path = "data", mode: str = "hybrid+rerank", k_cand: int = 30):
        if mode not in {"bm25", "hybrid", "hybrid+rerank"}:
            raise ValueError(mode)
        self.mode, self.k_cand = mode, k_cand
        self.chunks = load_corpus(data_dir, context_header=True)
        self.bm25 = BM25(self.chunks)
        self.dense = Dense(self.chunks) if mode != "bm25" else None
        self.reranker = Reranker(self.chunks) if mode == "hybrid+rerank" else None

    def search(self, query: str, role: str, k: int = 5, doc_type: str | None = None) -> tuple[list[Hit], bool]:
        """Returns (hits, found). `found` is False when nothing clears the relevance threshold."""
        allowed = allowed_indices(self.chunks, role)
        if doc_type:
            want = DOC_TYPES[doc_type]
            allowed = {i for i in allowed if self.chunks[i].meta.get("doc_type") == want}
        if not allowed:
            return [], False
        lists = [self.bm25.search(query, self.k_cand, allowed)]
        if self.dense:
            lists.append(self.dense.search(query, self.k_cand, allowed))
        cands = rrf(lists, k=self.k_cand) if len(lists) > 1 else lists[0]
        if self.reranker:
            ranked = self.reranker.rerank(query, cands, k)
            hits = [Hit(self.chunks[i], s) for i, s in ranked if s >= RERANK_MIN_SCORE]
            return hits, bool(hits)
        hits = [Hit(self.chunks[i], s) for i, s in cands[:k] if s > 0]
        return hits, bool(hits)

    def get(self, doc_id: str, clause: str | None, role: str) -> list[Chunk]:
        allowed = allowed_indices(self.chunks, role)
        return [c for i, c in enumerate(self.chunks)
                if i in allowed and c.doc_id == doc_id and (clause is None or c.clause == str(clause))]
