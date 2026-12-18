"""Text embeddings. The default runs locally (no API key, no data leaves the machine)."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    # Below this cosine similarity the best match is treated as "nothing relevant".
    min_similarity: float

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class FastEmbedEmbedder:
    """ONNX model via fastembed. The model (~70 MB) is downloaded once on first use."""

    # 0.5 drops clearly off-topic questions only. It can't tell "share price" (0.72) from a real
    # question (0.59) in the eval, so deciding "the handbook doesn't say" is left to the model.
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", min_similarity: float = 0.5) -> None:
        from fastembed import TextEmbedding  # imported lazily: tests don't need it

        self.name = f"fastembed:{model_name}"
        self.min_similarity = min_similarity
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _normalize(np.array(list(self._model.passage_embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.array(next(iter(self._model.query_embed(text))), dtype=np.float32))


class HashingEmbedder:
    """Deterministic bag-of-words vectors. For tests and offline runs, not for real use."""

    def __init__(self, dim: int = 512, min_similarity: float = 0.15) -> None:
        self.name = f"hashing:{dim}"
        self.dim = dim
        self.min_similarity = min_similarity
        self.calls = 0

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "little")
            vec[bucket % self.dim] += 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vector(text))
