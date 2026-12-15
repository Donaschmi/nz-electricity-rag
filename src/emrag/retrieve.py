"""Query-time retrieval: embed the question, run the permission-filtered hybrid search."""

from __future__ import annotations

from collections.abc import Sequence

from emrag.embed import Embedder
from emrag.models import Hit
from emrag.stores.base import VectorStore

PUBLIC = "public"


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def search(self, question: str, groups: Sequence[str] = (), k: int = 5) -> list[Hit]:
        # Everyone can see public documents; extra groups come from the caller's identity.
        allowed = sorted({PUBLIC, *groups})
        vector = self.embedder.embed_query(question)
        return self.store.search(question, vector, k, allowed)
