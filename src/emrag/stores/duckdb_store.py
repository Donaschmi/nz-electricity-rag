"""Local index in a single DuckDB file: BM25 (fts extension) + exact cosine search.

Mirrors what Azure AI Search does for a hybrid query, so results and the
evaluation are comparable between the two backends:

  Azure AI Search                       DuckDB here
  -----------------------------------   ------------------------------------------
  searchable fields, BM25               fts extension, match_bm25 over title/section/text
  vector field + HNSW (approximate)     array_cosine_similarity (exact; 3k rows = ms)
  hybrid query, RRF fusion              rrf_fuse() over the two rankings
  $filter on Collection(Edm.String)     WHERE list_has_any(access, $groups)
  mergeOrUpload / delete by key         DELETE + INSERT by chunk_id

The permission filter is applied *inside* both queries, before ranking, so text a
user may not see is never returned to the application at all.
"""

from __future__ import annotations

from collections.abc import Sequence

import duckdb
import numpy as np

from emrag.models import Chunk, Hit, IndexedDoc
from emrag.stores.base import rrf_fuse

CANDIDATES = 50  # per ranking, before fusion

_COLUMNS = (
    "chunk_id, doc_id, ordinal, text, title, section, url, access, content_hash, last_modified"
)


def _load_fts(con: duckdb.DuckDBPyConnection) -> None:
    try:
        con.execute("LOAD fts")
    except duckdb.Error:
        con.execute("INSTALL fts")
        con.execute("LOAD fts")


class DuckDBStore:
    def __init__(self, path: str = ":memory:", vector_weight: float = 1.0):
        self.vector_weight = vector_weight
        self.con = duckdb.connect(path)
        _load_fts(self.con)
        self.dim: int | None = None
        self._fts_dirty = False
        if self._table_exists():
            self.dim = self.con.execute(
                "SELECT value::INT FROM emrag_meta WHERE key = 'dim'"
            ).fetchone()[0]

    # -- schema -------------------------------------------------------------
    def _table_exists(self) -> bool:
        return bool(
            self.con.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name = 'chunks'"
            ).fetchone()[0]
        )

    def ensure_schema(self, dim: int) -> None:
        if self._table_exists():
            if self.dim != dim:
                raise ValueError(
                    f"Index was built with {self.dim}-d vectors, embedder gives {dim}-d. "
                    "Vectors are model-specific: rebuild the index after changing models."
                )
            return
        self.con.execute(
            f"""
            CREATE TABLE chunks (
                chunk_id      VARCHAR PRIMARY KEY,
                doc_id        VARCHAR NOT NULL,
                ordinal       INTEGER NOT NULL,
                text          VARCHAR NOT NULL,
                title         VARCHAR,
                section       VARCHAR,
                url           VARCHAR,
                access        VARCHAR[] NOT NULL,
                content_hash  VARCHAR NOT NULL,
                last_modified VARCHAR,
                embedding     FLOAT[{dim}] NOT NULL
            )
            """
        )
        self.con.execute("CREATE TABLE emrag_meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
        self.con.execute("INSERT INTO emrag_meta VALUES ('dim', ?)", [str(dim)])
        self.dim = dim
        self._fts_dirty = True

    # -- writes -------------------------------------------------------------
    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        assert len(chunks) == len(vectors)
        self.delete([c.chunk_id for c in chunks])
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.ordinal,
                c.text,
                c.title,
                c.section,
                c.url,
                list(c.access),
                c.content_hash,
                c.last_modified,
                v.astype(float).tolist(),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self.con.executemany(
            f"INSERT INTO chunks ({_COLUMNS}, embedding) VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows
        )
        self._fts_dirty = True

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        self.con.execute(
            "DELETE FROM chunks WHERE chunk_id IN (SELECT unnest(?))", [list(chunk_ids)]
        )
        self._fts_dirty = True

    def flush(self) -> None:
        """(Re)build the BM25 index. DuckDB's fts index is a snapshot, not live."""
        if self._fts_dirty and self._table_exists():
            self.con.execute(
                "PRAGMA create_fts_index('chunks', 'chunk_id', 'title', 'section', 'text', "
                "stemmer='english', stopwords='english', overwrite=1)"
            )
            self._fts_dirty = False

    def close(self) -> None:
        self.flush()
        self.con.close()

    # -- reads --------------------------------------------------------------
    def indexed_docs(self) -> dict[str, IndexedDoc]:
        if not self._table_exists():
            return {}
        rows = self.con.execute(
            "SELECT doc_id, any_value(content_hash), list(chunk_id) FROM chunks GROUP BY doc_id"
        ).fetchall()
        return {d: IndexedDoc(d, h, frozenset(ids)) for d, h, ids in rows}

    def count(self) -> int:
        return (
            self.con.execute("SELECT count(*) FROM chunks").fetchone()[0]
            if self._table_exists()
            else 0
        )

    def search(
        self,
        text: str,
        vector: np.ndarray,
        k: int,
        groups: Sequence[str],
        mode: str = "hybrid",
    ) -> list[Hit]:
        """mode: "hybrid" (default), "vector" or "keyword" (the latter two for ablations)."""
        if not self._table_exists():
            return []
        self.flush()
        groups = list(groups)
        qvec = vector.astype(float).tolist()
        vec_rows = self.con.execute(
            f"""
            SELECT chunk_id, array_cosine_similarity(embedding, ?::FLOAT[{self.dim}]) AS cos
            FROM chunks
            WHERE list_has_any(access, ?::VARCHAR[])
            ORDER BY cos DESC
            LIMIT {CANDIDATES}
            """,
            [qvec, groups],
        ).fetchall()
        kw_rows = self.con.execute(
            f"""
            SELECT chunk_id, score FROM (
                SELECT chunk_id, fts_main_chunks.match_bm25(chunk_id, ?) AS score, access
                FROM chunks
            )
            WHERE score IS NOT NULL AND list_has_any(access, ?::VARCHAR[])
            ORDER BY score DESC
            LIMIT {CANDIDATES}
            """,
            [text, groups],
        ).fetchall()

        rankings = {
            "hybrid": [[r[0] for r in vec_rows], [r[0] for r in kw_rows]],
            "vector": [[r[0] for r in vec_rows]],
            "keyword": [[r[0] for r in kw_rows]],
        }[mode]
        weights = [self.vector_weight, 1.0] if mode == "hybrid" else None
        fused = rrf_fuse(rankings, weights=weights)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        if not top:
            return []
        rows = self.con.execute(
            f"""
            SELECT {_COLUMNS}, array_cosine_similarity(embedding, ?::FLOAT[{self.dim}])
            FROM chunks WHERE chunk_id IN (SELECT unnest(?))
            """,
            [qvec, top],
        ).fetchall()
        by_id = {r[0]: r for r in rows}
        hits = []
        for cid in top:
            r = by_id[cid]
            chunk = Chunk(
                chunk_id=r[0],
                doc_id=r[1],
                ordinal=r[2],
                text=r[3],
                title=r[4],
                section=r[5],
                url=r[6],
                access=tuple(r[7]),
                content_hash=r[8],
                last_modified=r[9],
            )
            hits.append(Hit(chunk=chunk, score=fused[cid], vector_score=float(r[10])))
        return hits
