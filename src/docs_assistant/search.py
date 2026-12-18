"""Hybrid retrieval: BM25 keywords + embedding similarity, merged with reciprocal rank fusion.

Access control happens here, before anything reaches the model: a role only ever searches the
chunks of documents it is allowed to read.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .chunking import Chunk
from .config import ROLES
from .embeddings import Embedder

Mode = Literal["hybrid", "bm25", "dense"]
RRF_K = 60

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from have how i if in is it my of on or our so that the
    their there this to was we what when where which who will with you your me am get gets got
    much many any some should would could""".split()
)


def _stem(word: str) -> str:
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9€]+", text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(doc) for doc in corpus]
        self.lengths = np.array([len(doc) for doc in corpus], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if len(corpus) else 0.0
        df = Counter(term for doc in corpus for term in set(doc))
        n = len(corpus)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: list[str], candidates: np.ndarray) -> np.ndarray:
        out = np.zeros(len(candidates), dtype=np.float32)
        terms = [t for t in dict.fromkeys(query) if t in self.idf]
        for j, i in enumerate(candidates):
            tf, norm = self.tf[i], self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
            out[j] = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if tf[t])
        return out


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    dense: float
    bm25: float


class Searcher:
    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, embedder: Embedder, default_mode: Mode = "hybrid") -> None:
        self.default_mode: Mode = default_mode
        self.chunks = chunks
        self.matrix = matrix
        self.embedder = embedder
        self.bm25 = BM25([tokenize(c.search_text()) for c in chunks])
        self._audiences = np.array([c.audience for c in chunks], dtype=object)

    def visible(self, role: str) -> np.ndarray:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        allowed = ROLES[role]
        return np.array([i for i, a in enumerate(self._audiences) if a in allowed], dtype=np.int64)

    def search(self, query: str, role: str, k: int = 5, mode: Mode | None = None) -> list[Hit]:
        mode = mode or self.default_mode
        candidates = self.visible(role)
        if not query.strip() or len(candidates) == 0:
            return []

        bm = self.bm25.scores(tokenize(query), candidates)
        dense = self.matrix[candidates] @ self.embedder.embed_query(query)

        if mode == "bm25":
            if bm.max() <= 0:
                return []
            score = bm
        else:
            # Relevance gate: if even the closest chunk is far away, the answer is not in the documents.
            if dense.max() < self.embedder.min_similarity:
                return []
            if mode == "dense":
                score = dense
            else:
                score = np.zeros(len(candidates), dtype=np.float64)
                for rank, j in enumerate(np.argsort(-dense)):
                    score[j] += 1 / (RRF_K + rank + 1)
                matched = np.flatnonzero(bm > 0)
                for rank, j in enumerate(matched[np.argsort(-bm[matched])]):
                    score[j] += 1 / (RRF_K + rank + 1)

        top = np.argsort(-score)[:k]
        return [
            Hit(chunk=self.chunks[candidates[j]], score=float(score[j]), dense=float(dense[j]), bm25=float(bm[j]))
            for j in top
        ]
