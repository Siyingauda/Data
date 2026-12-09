"""Retrievers: BM25 (pure python), dense (sentence-transformers), hybrid (RRF),
and an optional cross-encoder re-ranker. All return [(chunk_index, score)].

Access control is applied *before* ranking via `allowed`, a set of chunk
indices the caller may see, so restricted content never reaches the LLM.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .chunking import Chunk

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to and or in on for with is are be by at as this that it its we our us "
           "do does what which who how when will any from".split())

ACCESS_BY_ROLE = {
    "ap_officer": {"internal"},
    "ar_officer": {"internal"},
    "finance_manager": {"internal"},
    "cfo_office": {"internal", "restricted"},
    "admin": {"internal", "restricted"},
}


def tokenize(s: str) -> list[str]:
    return [t for t in TOKEN.findall(s.lower()) if t not in STOP]


def allowed_indices(chunks: list[Chunk], role: str) -> set[int]:
    levels = ACCESS_BY_ROLE.get(role, set())
    return {i for i, c in enumerate(chunks) if c.meta.get("access_level", "internal") in levels}


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokenize(c.text) for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.len = np.array([len(d) for d in self.docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, q: str, k: int = 10, allowed: set[int] | None = None):
        qt = tokenize(q)
        scores = np.zeros(len(self.docs))
        for i, tf in enumerate(self.tf):
            if allowed is not None and i not in allowed:
                scores[i] = -np.inf
                continue
            s = 0.0
            for t in qt:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores[i] = s
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > -np.inf]


class Dense:
    def __init__(self, chunks: list[Chunk], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.emb = self.model.encode([c.text for c in chunks], normalize_embeddings=True,
                                     batch_size=64, show_progress_bar=False)

    def search(self, q: str, k: int = 10, allowed: set[int] | None = None):
        qv = self.model.encode([q], normalize_embeddings=True)[0]
        scores = self.emb @ qv
        if allowed is not None:
            mask = np.full(len(scores), -np.inf)
            mask[list(allowed)] = 0
            scores = scores + mask
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > -np.inf]


def rrf(result_lists: list[list[tuple[int, float]]], k: int = 10, c: int = 60):
    """Reciprocal Rank Fusion: score = sum 1/(c + rank)."""
    agg: dict[int, float] = {}
    for res in result_lists:
        for rank, (i, _) in enumerate(res, 1):
            agg[i] = agg.get(i, 0.0) + 1.0 / (c + rank)
    return sorted(agg.items(), key=lambda x: -x[1])[:k]


class Reranker:
    def __init__(self, chunks: list[Chunk], model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self.chunks = chunks

    def rerank(self, q: str, candidates: list[tuple[int, float]], k: int = 10):
        if not candidates:
            return []
        scores = self.model.predict([(q, self.chunks[i].text) for i, _ in candidates], show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))[:k]
        return [(candidates[j][0], float(scores[j])) for j in order]
