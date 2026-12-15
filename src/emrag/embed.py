"""Embedding models behind one small interface, so the model is swappable."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """BAAI/bge-small-en-v1.5 via fastembed (ONNX on CPU).

    Free, no API key, ~130 MB download, 384 dimensions, deterministic, so the
    evaluation in CI is reproducible. bge models expect an instruction prefix on
    queries; fastembed's `query_embed` adds it for us.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        from fastembed import TextEmbedding  # imported lazily: heavy

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.dim = len(next(iter(self._model.embed(["probe"]))))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = np.array(list(self._model.embed(list(texts), batch_size=64)), dtype=np.float32)
        return _l2norm(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        return _l2norm(np.array(list(self._model.query_embed(text))[0], dtype=np.float32))


class HashingEmbedder:
    """Deterministic bag-of-words embedder for unit tests (no download, no network).

    Not semantically meaningful beyond word overlap; tests that need real
    semantics use the evaluation suite with FastEmbedder instead.
    """

    def __init__(self, dim: int = 384):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _l2norm(v)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self._vec(t) for t in texts], dtype=np.float32).reshape(-1, self.dim)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def _l2norm(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norm == 0, 1, norm)


def get_embedder(model_name: str, cache_dir: str | None = None) -> Embedder:
    if model_name.startswith("hashing"):
        return HashingEmbedder()
    return FastEmbedder(model_name, cache_dir=cache_dir)
