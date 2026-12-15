"""Azure AI Search implementation of the VectorStore contract (works on the Free tier).

Mapping of concepts:
- One search document per chunk; key = chunk_id.
- `access` is a filterable Collection(Edm.String) of group names. Queries add
  `access/any(g: search.in(g, 'public,staff', ','))`: Azure's documented
  "security trimming" pattern. With Entra ID you would store group object ids here.
- Hybrid query = BM25 over title/section/text + HNSW vector query, fused by Azure
  with RRF. `vector_filter_mode="preFilter"` applies the permission filter
  *before* the nearest-neighbour search, so we never get k results that are
  all filtered away (and never see restricted chunks).
- `doc_id` and `content_hash` are stored on every chunk, so the index itself is the
  sync state (see `indexed_docs`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import numpy as np

from emrag.models import Chunk, Hit, IndexedDoc

log = logging.getLogger(__name__)

CANDIDATES = 50
BATCH = 500  # well under the 1000 docs / 16 MB per-request limit
_SELECT = [
    "chunk_id",
    "doc_id",
    "ordinal",
    "text",
    "title",
    "section",
    "url",
    "access",
    "content_hash",
    "last_modified",
]


def index_definition(name: str, dim: int):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        HnswParameters,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SimpleField,
        VectorSearch,
        VectorSearchAlgorithmMetric,
        VectorSearchProfile,
    )

    s = SearchFieldDataType
    fields = [
        SimpleField(name="chunk_id", type=s.String, key=True, filterable=True),
        SimpleField(name="doc_id", type=s.String, filterable=True, facetable=True),
        SimpleField(name="ordinal", type=s.Int32),
        SearchableField(name="title", type=s.String, analyzer_name="en.microsoft"),
        SearchableField(name="section", type=s.String, analyzer_name="en.microsoft"),
        SearchableField(name="text", type=s.String, analyzer_name="en.microsoft"),
        SimpleField(name="url", type=s.String),
        SimpleField(name="access", type=s.Collection(s.String), filterable=True),
        SimpleField(name="content_hash", type=s.String, filterable=True),
        SimpleField(name="last_modified", type=s.String, filterable=True, sortable=True),
        SearchField(
            name="embedding",
            type=s.Collection(s.Single),
            searchable=True,
            vector_search_dimensions=dim,
            vector_search_profile_name="hnsw-cosine",
            # Returned with results so the "is anything relevant?" gate can use the same
            # cosine similarity as the local store (the hybrid @search.score is RRF).
            retrievable=True,
            stored=True,
        ),
    ]
    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name="hnsw",
                parameters=HnswParameters(metric=VectorSearchAlgorithmMetric.COSINE),
            )
        ],
        profiles=[VectorSearchProfile(name="hnsw-cosine", algorithm_configuration_name="hnsw")],
    )
    return SearchIndex(name=name, fields=fields, vector_search=vector_search)


def access_filter(groups: Sequence[str]) -> str:
    for g in groups:
        if not g.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"invalid group name: {g!r}")  # never interpolate untrusted text
    return f"access/any(g: search.in(g, '{','.join(groups)}', ','))"


class AzureSearchStore:
    def __init__(self, endpoint: str, api_key: str, index_name: str, vector_weight: float = 1.0):
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient

        self.vector_weight = vector_weight
        cred = AzureKeyCredential(api_key)
        self.index_name = index_name
        self.index_client = SearchIndexClient(endpoint, cred)
        self.client = SearchClient(endpoint, index_name, cred)

    def ensure_schema(self, dim: int) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        created = self.index_client.create_or_update_index(index_definition(self.index_name, dim))
        log.info("index %s ready (%d fields)", created.name, len(created.fields))
        # A new index can take a moment to become visible to the data-plane endpoint.
        for attempt in range(10):
            try:
                self.client.get_document_count()
                return
            except ResourceNotFoundError:
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"index {self.index_name!r} was created but never became available")

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        docs = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "ordinal": c.ordinal,
                "title": c.title,
                "section": c.section,
                "text": c.text,
                "url": c.url,
                "access": list(c.access),
                "content_hash": c.content_hash,
                "last_modified": c.last_modified,
                "embedding": v.astype(float).tolist(),
            }
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(docs), BATCH):
            results = self.client.merge_or_upload_documents(docs[i : i + BATCH])
            failed = [r.key for r in results if not r.succeeded]
            if failed:
                raise RuntimeError(f"Azure AI Search rejected {len(failed)} docs: {failed[:5]}")

    def delete(self, chunk_ids: Sequence[str]) -> None:
        ids = list(chunk_ids)
        for i in range(0, len(ids), BATCH):
            self.client.delete_documents([{"chunk_id": cid} for cid in ids[i : i + BATCH]])

    def flush(self) -> None:  # writes are live in Azure (after ~1s refresh)
        pass

    def close(self) -> None:
        self.client.close()
        self.index_client.close()

    def indexed_docs(self) -> dict[str, IndexedDoc]:
        from azure.core.exceptions import ResourceNotFoundError

        acc: dict[str, tuple[str, set[str]]] = {}
        try:
            for r in self.client.search(
                search_text="*", select=["chunk_id", "doc_id", "content_hash"], top=100_000
            ):
                h, ids = acc.setdefault(r["doc_id"], (r["content_hash"], set()))
                ids.add(r["chunk_id"])
        except ResourceNotFoundError:
            return {}
        return {d: IndexedDoc(d, h, frozenset(ids)) for d, (h, ids) in acc.items()}

    def search(
        self,
        text: str,
        vector: np.ndarray,
        k: int,
        groups: Sequence[str],
        mode: str = "hybrid",
    ) -> list[Hit]:
        """mode: "hybrid" (default), "vector" or "keyword" (the latter two for ablations)."""
        from azure.search.documents.models import VectorizedQuery

        vq = VectorizedQuery(
            vector=vector.astype(float).tolist(),
            k_nearest_neighbors=CANDIDATES,
            fields="embedding",
            weight=self.vector_weight,
        )
        results = self.client.search(
            search_text=None if mode == "vector" else text,
            vector_queries=None if mode == "keyword" else [vq],
            vector_filter_mode="preFilter",
            filter=access_filter(groups),
            select=[*_SELECT, "embedding"],
            top=k,
        )
        hits = []
        for r in results:
            emb = np.asarray(r["embedding"], dtype=np.float32)
            cos = float(emb @ vector / (np.linalg.norm(emb) * np.linalg.norm(vector) or 1.0))
            chunk = Chunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                ordinal=r["ordinal"],
                text=r["text"],
                title=r["title"],
                section=r["section"],
                url=r["url"],
                access=tuple(r["access"]),
                content_hash=r["content_hash"],
                last_modified=r.get("last_modified"),
            )
            hits.append(Hit(chunk=chunk, score=float(r["@search.score"]), vector_score=cos))
        return hits
