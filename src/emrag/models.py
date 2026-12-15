"""Plain data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Section:
    """A run of text under one heading path, e.g. ("Spot market", "How prices are set")."""

    heading_path: tuple[str, ...]
    text: str

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)


@dataclass(frozen=True)
class Document:
    """One source document after extraction, before chunking."""

    doc_id: str
    url: str
    title: str
    sections: tuple[Section, ...]
    access: tuple[str, ...]
    content_hash: str
    last_modified: str | None = None  # ISO date (YYYY-MM-DD) when known
    source_type: str = "web"


@dataclass(frozen=True)
class Chunk:
    """The unit that is embedded, indexed and cited."""

    chunk_id: str  # f"{doc_id}__{ordinal:04d}" (Azure keys allow letters, digits, _ - =)
    doc_id: str
    ordinal: int
    text: str
    title: str
    section: str
    url: str
    access: tuple[str, ...]
    content_hash: str  # hash of the *document* this chunk came from
    last_modified: str | None = None

    @property
    def embed_text(self) -> str:
        """Text sent to the embedding model.

        Prefixing the document title and section path gives each chunk the context
        it lost when it was cut out of the page ("contextual chunk headers").
        """
        header = self.title if not self.section else f"{self.title} — {self.section}"
        return f"{header}\n\n{self.text}"


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its scores."""

    chunk: Chunk
    score: float  # fused (RRF) score used for ranking
    vector_score: float  # cosine similarity, used for the "is anything relevant?" decision


@dataclass(frozen=True)
class IndexedDoc:
    """What the index currently holds for one document (the sync state)."""

    doc_id: str
    content_hash: str
    chunk_ids: frozenset[str] = field(default_factory=frozenset)
