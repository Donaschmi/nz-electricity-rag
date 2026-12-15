"""Keep the index in step with its sources. Safe to re-run: unchanged input -> no writes.

For every run we compare "what the sources say now" with "what the index holds"
(read back from the index itself):

  in sources, not in index           -> NEW:       chunk, embed, upsert
  in both, content_hash differs      -> CHANGED:   chunk, embed, upsert, then delete
                                                    chunk ids that no longer exist
  in both, same content_hash         -> UNCHANGED: nothing (no embedding cost)
  in index, not in sources           -> DELETED:   delete all its chunks

For CHANGED documents we upsert first and delete stale chunks second, so there is
no moment where a document has zero chunks in the index.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from emrag.chunk import ChunkConfig, chunk_document
from emrag.embed import Embedder
from emrag.extract import extract_html, extract_markdown
from emrag.fetch import load_index, read_snapshot, snapshot_path
from emrag.models import Document, IndexedDoc
from emrag.sources import SourceList
from emrag.stores.base import VectorStore

log = logging.getLogger(__name__)


@dataclass
class SyncPlan:
    new: list[Document] = field(default_factory=list)
    changed: list[Document] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[IndexedDoc] = field(default_factory=list)

    @property
    def is_noop(self) -> bool:
        return not (self.new or self.changed or self.deleted)


@dataclass
class SyncReport:
    new: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    chunks_upserted: int = 0
    chunks_deleted: int = 0

    def summary(self) -> str:
        return (
            f"new={len(self.new)} changed={len(self.changed)} unchanged={len(self.unchanged)} "
            f"deleted={len(self.deleted)} chunks_upserted={self.chunks_upserted} "
            f"chunks_deleted={self.chunks_deleted}"
        )


def load_documents(sources: SourceList, snapshot_dir: str | Path) -> list[Document]:
    """Documents as they should be indexed now: snapshot HTML + local markdown notes.

    Access labels come from sources.yaml (web) or front matter (local), never from
    the snapshot, so changing a label re-indexes the document.
    """
    snapshot_dir = Path(snapshot_dir)
    index = load_index(snapshot_dir)
    docs: list[Document] = []
    for src in sources.web:
        meta = index.get(src.doc_id)
        if meta is None or not snapshot_path(snapshot_dir, src.doc_id).exists():
            log.warning("no snapshot for %s (run `emrag fetch`); skipping", src.url)
            continue
        doc = extract_html(
            read_snapshot(snapshot_dir, src.doc_id),
            doc_id=src.doc_id,
            url=src.url,
            access=src.access,
            last_modified_header=meta.get("last_modified_header"),
            first_seen=(meta.get("fetched_at") or "")[:10] or None,
        )
        if not doc.sections:
            log.warning("no text extracted from %s; skipping", src.url)
            continue
        docs.append(doc)
    for local in sources.local:
        for path in sorted(local.path.glob(local.glob)):
            docs.append(extract_markdown(path))
    return docs


def plan_sync(docs: Iterable[Document], indexed: dict[str, IndexedDoc]) -> SyncPlan:
    plan = SyncPlan()
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate doc_id {doc.doc_id}")
        seen.add(doc.doc_id)
        current = indexed.get(doc.doc_id)
        if current is None:
            plan.new.append(doc)
        elif current.content_hash != doc.content_hash:
            plan.changed.append(doc)
        else:
            plan.unchanged.append(doc.doc_id)
    plan.deleted = [d for doc_id, d in sorted(indexed.items()) if doc_id not in seen]
    return plan


def apply_sync(
    plan: SyncPlan,
    store: VectorStore,
    embedder: Embedder,
    chunk_cfg: ChunkConfig | None = None,
    indexed: dict[str, IndexedDoc] | None = None,
) -> SyncReport:
    indexed = indexed or {}
    report = SyncReport(unchanged=list(plan.unchanged))
    store.ensure_schema(embedder.dim)

    for doc in [*plan.new, *plan.changed]:
        chunks = chunk_document(doc, chunk_cfg)
        vectors = embedder.embed_documents([c.embed_text for c in chunks])
        store.upsert(chunks, vectors)
        report.chunks_upserted += len(chunks)
        old = indexed.get(doc.doc_id)
        if old:
            stale = sorted(old.chunk_ids - {c.chunk_id for c in chunks})
            store.delete(stale)
            report.chunks_deleted += len(stale)
            report.changed.append(doc.doc_id)
        else:
            report.new.append(doc.doc_id)

    for gone in plan.deleted:
        store.delete(sorted(gone.chunk_ids))
        report.chunks_deleted += len(gone.chunk_ids)
        report.deleted.append(gone.doc_id)

    flush = getattr(store, "flush", None)
    if flush:
        flush()
    return report


def sync(
    docs: list[Document],
    store: VectorStore,
    embedder: Embedder,
    chunk_cfg: ChunkConfig | None = None,
) -> SyncReport:
    indexed = store.indexed_docs()
    plan = plan_sync(docs, indexed)
    return apply_sync(plan, store, embedder, chunk_cfg, indexed)
