"""The retrieval-layer contract. DuckDB (local/CI) and Azure AI Search both implement it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from emrag.models import Chunk, Hit, IndexedDoc


class VectorStore(Protocol):
    def ensure_schema(self, dim: int) -> None:
        """Create the index if it does not exist (idempotent)."""

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Insert or replace chunks by chunk_id."""

    def delete(self, chunk_ids: Sequence[str]) -> None:
        """Delete chunks by id. Unknown ids are ignored."""

    def indexed_docs(self) -> dict[str, IndexedDoc]:
        """What the index currently holds, per document.

        The index itself is the sync state: there is no separate manifest that
        could drift out of step with what is actually searchable.
        """

    def search(self, text: str, vector: np.ndarray, k: int, groups: Sequence[str]) -> list[Hit]:
        """Hybrid (keyword + vector) search restricted to chunks visible to `groups`."""


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank(d)).

    Rank-based, so BM25 scores and cosine similarities never need to be put on
    the same scale. k=60 is the constant from the original paper and the one
    Azure AI Search uses for hybrid queries.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores
